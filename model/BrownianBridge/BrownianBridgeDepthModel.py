import pdb

import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from tqdm.autonotebook import tqdm
import numpy as np
import os

from model.utils import extract, default
from model.BrownianBridge.base.modules.diffusionmodules.openaimodel import UNetModel
from model.BrownianBridge.base.modules.encoders.modules import SpatialRescaler


class BrownianBridgeModel(nn.Module):
    def __init__(self, model_config):
        super().__init__()
        self.model_config = model_config

        self.depth_map_train_path = model_config.depth_map_train_path
        self.depth_map_val_path = model_config.depth_map_val_path

        # model hyperparameters
        model_params = model_config.BB.params
        self.num_timesteps = model_params.num_timesteps
        self.mt_type = model_params.mt_type
        self.max_var = model_params.max_var if model_params.__contains__("max_var") else 1
        self.eta = model_params.eta if model_params.__contains__("eta") else 1
        self.skip_sample = model_params.skip_sample
        self.sample_type = model_params.sample_type
        self.sample_step = model_params.sample_step
        self.steps = None
        self.register_schedule()

        # loss and objective
        self.loss_type = model_params.loss_type
        self.objective = model_params.objective

        # UNet
        self.image_size = model_params.UNetParams.image_size
        self.channels = model_params.UNetParams.in_channels
        self.condition_key = model_params.UNetParams.condition_key

        self.denoise_fn = UNetModel(**vars(model_params.UNetParams))

    def register_schedule(self):
        T = self.num_timesteps

        if self.mt_type == "linear":
            m_min, m_max = 0.001, 0.999
            m_t = np.linspace(m_min, m_max, T)
        elif self.mt_type == "sin":
            m_t = 1.0075 ** np.linspace(0, T, T)
            m_t = m_t / m_t[-1]
            m_t[-1] = 0.999
        else:
            raise NotImplementedError
        m_tminus = np.append(0, m_t[:-1])

        variance_t = 2. * (m_t - m_t ** 2) * self.max_var
        variance_tminus = np.append(0., variance_t[:-1])
        variance_t_tminus = variance_t - variance_tminus * ((1. - m_t) / (1. - m_tminus)) ** 2
        posterior_variance_t = variance_t_tminus * variance_tminus / variance_t

        to_torch = partial(torch.tensor, dtype=torch.float32)
        self.register_buffer('m_t', to_torch(m_t))
        self.register_buffer('m_tminus', to_torch(m_tminus))
        self.register_buffer('variance_t', to_torch(variance_t))
        self.register_buffer('variance_tminus', to_torch(variance_tminus))
        self.register_buffer('variance_t_tminus', to_torch(variance_t_tminus))
        self.register_buffer('posterior_variance_t', to_torch(posterior_variance_t))

        if self.skip_sample:
            if self.sample_type == 'linear':
                midsteps = torch.arange(self.num_timesteps - 1, 1,
                                        step=-((self.num_timesteps - 1) / (self.sample_step - 2))).long()
                self.steps = torch.cat((midsteps, torch.Tensor([1, 0]).long()), dim=0)
            elif self.sample_type == 'cosine':
                steps = np.linspace(start=0, stop=self.num_timesteps, num=self.sample_step + 1)
                steps = (np.cos(steps / self.num_timesteps * np.pi) + 1.) / 2. * self.num_timesteps
                self.steps = torch.from_numpy(steps)
        else:
            self.steps = torch.arange(self.num_timesteps-1, -1, -1)

    def apply(self, weight_init):
        self.denoise_fn.apply(weight_init)
        return self

    def get_parameters(self):
        return self.denoise_fn.parameters()

    def get_depth_map(self, x_name, x_cond_latent, stage):
        """
        Load pre-computed depth maps (same format as CPDM attention maps)
        
        Args:
            x_name: list of image names (without extensions)
            x_cond_latent: brightfield latent (for device and shape reference)
            stage: 'train' or 'val'
            
        Returns:
            depth_maps: (B, 1, H, W) tensor of depth maps
        """
        # Debug the mismatch
        # print(f"🔍 get_depth_map debug:")
        # print(f"   x_name length: {len(x_name)}")
        # print(f"   x_cond_latent batch size: {x_cond_latent.shape[0]}")
        # print(f"   stage: {stage}")
        
        # Choose depth map path based on stage (same as CPDM)
        depth_map_path = self.depth_map_val_path
        if stage == 'train':
            depth_map_path = self.depth_map_train_path
        
        # Use the actual x_cond_latent batch size as the target
        expected_batch_size = x_cond_latent.shape[0]
        actual_name_count = len(x_name)
        
        #print(f"   Loading {min(expected_batch_size, actual_name_count)} depth maps")
        
        conditions = []
        
        # Load only as many as we need (min of name count and expected batch size)
        load_count = min(expected_batch_size, actual_name_count)
        
        for i in range(load_count):
            try:
                # Load pre-computed depth map (same as CPDM attention maps)
                depth_file = os.path.join(depth_map_path, f'{x_name[i]}.npy')
                np_cond = np.load(depth_file, allow_pickle=True)
                
                # Convert to tensor (same as CPDM)
                tensor = torch.from_numpy(np_cond).float()
                
                # Add batch and channel dimensions if needed
                if len(tensor.shape) == 2:  # (H, W)
                    tensor = tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
                elif len(tensor.shape) == 3:  # (C, H, W) or (H, W, C)
                    if tensor.shape[0] in [1, 3]:  # (C, H, W)
                        tensor = tensor.unsqueeze(0)  # (1, C, H, W)
                        if tensor.shape[1] == 3:  # Convert RGB to grayscale
                            tensor = tensor.mean(dim=1, keepdim=True)  # (1, 1, H, W)
                    else:  # (H, W, C)
                        tensor = tensor.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
                        if tensor.shape[1] == 3:  # Convert RGB to grayscale
                            tensor = tensor.mean(dim=1, keepdim=True)  # (1, 1, H, W)
                
                # Ensure single channel
                if tensor.shape[1] != 1:
                    tensor = tensor.mean(dim=1, keepdim=True)
                
                conditions.append(tensor)
                
            except Exception as e:
                print(f"Warning: Could not load depth map for {x_name[i]}: {e}")
                # Create zero tensor as fallback
                H, W = x_cond_latent.shape[-2:]  # Get spatial dimensions from latent
                # Scale up to image size (assuming 4x downsampling)
                img_H, img_W = H * 4, W * 4
                zero_tensor = torch.zeros(1, 1, img_H, img_W)
                conditions.append(zero_tensor)
        
        # If we need more depth maps than available, repeat the last one
        while len(conditions) < expected_batch_size:
            if conditions:
                conditions.append(conditions[-1].clone())
            else:
                # Create zero tensor as ultimate fallback
                H, W = x_cond_latent.shape[-2:]
                img_H, img_W = H * 4, W * 4
                zero_tensor = torch.zeros(1, 1, img_H, img_W)
                conditions.append(zero_tensor)
        
        # Concatenate all depth maps
        depth_batch = torch.cat(conditions, dim=0)  # (B, 1, H, W)
        
        # Move to same device as latent
        depth_batch = depth_batch.to(x_cond_latent.device)
        
        # print(f"   Final depth batch shape: {depth_batch.shape}")
        # print(f"   Expected batch size: {expected_batch_size}")
        
        # This should now match perfectly
        assert depth_batch.shape[0] == expected_batch_size, f"Depth batch size {depth_batch.shape[0]} != expected {expected_batch_size}"
        
        return depth_batch

    def forward(self, x, x_name, x_cond, stage, context=None):
        if self.condition_key == "nocond":
            context = None
        else:
            depth_map = self.get_depth_map(x_name, x_cond, stage)
            context = torch.cat([y, depth_map], dim=1) if context is None else context
        b, c, h, w, device, img_size, = *x.shape, x.device, self.image_size
        # print(h,w, img_size)
        assert h == img_size and w == img_size, f'height and width of image must be {img_size}'
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        return self.p_losses(x, y, context, t)

    def p_losses(self, x0, y, context, t, noise=None):
        """
        model loss
        :param x0: encoded x_ori, E(x_ori) = x0
        :param y: encoded y_ori, E(y_ori) = y
        :param y_ori: original source domain image
        :param t: timestep
        :param noise: Standard Gaussian Noise
        :return: loss
        """
        b, c, h, w = x0.shape
        noise = default(noise, lambda: torch.randn_like(x0))


        x_t, objective = self.q_sample(x0, y, t, noise)
        objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)

        # print(x0.shape, x_t.shape)

        if self.loss_type == 'l1':
            recloss = (objective - objective_recon).abs().mean()
        elif self.loss_type == 'l2':
            recloss = F.mse_loss(objective, objective_recon)
        else:
            raise NotImplementedError()

        x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon)
        log_dict = {
            "loss": recloss,
            "x0_recon": x0_recon
        }
        return recloss, log_dict

    def q_sample(self, x0, y, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x0))
        m_t = extract(self.m_t, t, x0.shape)
        var_t = extract(self.variance_t, t, x0.shape)
        sigma_t = torch.sqrt(var_t)

        if self.objective == 'grad':
            objective = m_t * (y - x0) + sigma_t * noise
        elif self.objective == 'noise':
            objective = noise
        elif self.objective == 'ysubx':
            objective = y - x0
        else:
            raise NotImplementedError()

        return (
            (1. - m_t) * x0 + m_t * y + sigma_t * noise,
            objective
        )

    def predict_x0_from_objective(self, x_t, y, t, objective_recon):
        if self.objective == 'grad':
            x0_recon = x_t - objective_recon
        elif self.objective == 'noise':
            m_t = extract(self.m_t, t, x_t.shape)
            var_t = extract(self.variance_t, t, x_t.shape)
            sigma_t = torch.sqrt(var_t)
            x0_recon = (x_t - m_t * y - sigma_t * objective_recon) / (1. - m_t)
        elif self.objective == 'ysubx':
            x0_recon = y - objective_recon
        else:
            raise NotImplementedError
        return x0_recon

    @torch.no_grad()
    def q_sample_loop(self, x0, y):
        imgs = [x0]
        for i in tqdm(range(self.num_timesteps), desc='q sampling loop', total=self.num_timesteps):
            t = torch.full((y.shape[0],), i, device=x0.device, dtype=torch.long)
            img, _ = self.q_sample(x0, y, t)
            imgs.append(img)
        return imgs

    @torch.no_grad()
    def p_sample(self, x_t, y, context, i, clip_denoised=False):
        b, *_, device = *x_t.shape, x_t.device
        if self.steps[i] == 0:
            t = torch.full((x_t.shape[0],), self.steps[i], device=x_t.device, dtype=torch.long)
            objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)
            x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon=objective_recon)
            if clip_denoised:
                x0_recon.clamp_(-1., 1.)
            return x0_recon, x0_recon
        else:
            t = torch.full((x_t.shape[0],), self.steps[i], device=x_t.device, dtype=torch.long)
            n_t = torch.full((x_t.shape[0],), self.steps[i+1], device=x_t.device, dtype=torch.long)

            objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)
            x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon=objective_recon)
            if clip_denoised:
                x0_recon.clamp_(-1., 1.)

            m_t = extract(self.m_t, t, x_t.shape)
            m_nt = extract(self.m_t, n_t, x_t.shape)
            var_t = extract(self.variance_t, t, x_t.shape)
            var_nt = extract(self.variance_t, n_t, x_t.shape)
            sigma2_t = (var_t - var_nt * (1. - m_t) ** 2 / (1. - m_nt) ** 2) * var_nt / var_t
            sigma_t = torch.sqrt(sigma2_t) * self.eta

            noise = torch.randn_like(x_t)
            x_tminus_mean = (1. - m_nt) * x0_recon + m_nt * y + torch.sqrt((var_nt - sigma2_t) / var_t) * \
                            (x_t - (1. - m_t) * x0_recon - m_t * y)

            return x_tminus_mean + sigma_t * noise, x0_recon

    @torch.no_grad()
    def p_sample_loop(self, y, context=None, clip_denoised=True, sample_mid_step=False):
        if self.condition_key == "nocond":
            context = None
        else:
            context = y if context is None else context

        if sample_mid_step:
            imgs, one_step_imgs = [y], []
            for i in tqdm(range(len(self.steps)), desc=f'sampling loop time step', total=len(self.steps)):
                img, x0_recon = self.p_sample(x_t=imgs[-1], y=y, context=context, i=i, clip_denoised=clip_denoised)
                imgs.append(img)
                one_step_imgs.append(x0_recon)
            return imgs, one_step_imgs
        else:
            img = y
            for i in tqdm(range(len(self.steps)), desc=f'sampling loop time step', total=len(self.steps)):
                img, _ = self.p_sample(x_t=img, y=y, context=context, i=i, clip_denoised=clip_denoised)
            return img

    @torch.no_grad()
    def sample(self, y, context=None, clip_denoised=True, sample_mid_step=False):
        return self.p_sample_loop(y, context, clip_denoised, sample_mid_step)

# # import pdb

# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# # from functools import partial
# # from tqdm.autonotebook import tqdm
# # import numpy as np

# # from model.utils import extract, default
# # from model.BrownianBridge.base.modules.diffusionmodules.openaimodel import UNetModel
# # from model.BrownianBridge.base.modules.encoders.modules import SpatialRescaler


# # class MorphologicalLoss(nn.Module):
# #     """
# #     Morphological loss using binary thresholding for shape fidelity
# #     """
# #     def __init__(self, threshold_value=0.0):
# #         super().__init__()
# #         self.threshold_value = threshold_value
        
# #     def get_binary_mask(self, image):
# #         """Apply binary thresholding"""
# #         return (image > self.threshold_value).float()
    
# #     def dice_loss(self, pred_mask, target_mask):
# #         """Calculate Dice loss"""
# #         smooth = 1e-6
# #         pred_flat = pred_mask.view(pred_mask.shape[0], -1)
# #         target_flat = target_mask.view(target_mask.shape[0], -1)
        
# #         intersection = (pred_flat * target_flat).sum(dim=1)
# #         dice = (2. * intersection + smooth) / (pred_flat.sum(dim=1) + target_flat.sum(dim=1) + smooth)
        
# #         return 1 - dice.mean()
    
# #     def iou_loss(self, pred_mask, target_mask):
# #         """Calculate IoU loss"""
# #         smooth = 1e-6
# #         pred_flat = pred_mask.view(pred_mask.shape[0], -1)
# #         target_flat = target_mask.view(target_mask.shape[0], -1)
        
# #         intersection = (pred_flat * target_flat).sum(dim=1)
# #         union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) - intersection
# #         iou = (intersection + smooth) / (union + smooth)
        
# #         return 1 - iou.mean()
    
# #     def boundary_loss(self, pred_mask, target_mask):
# #         """Calculate boundary preservation loss"""
# #         def get_boundaries(mask):
# #             # Simple edge detection using difference
# #             kernel = torch.ones(1, 1, 3, 3).to(mask.device)
# #             dilated = F.conv2d(mask, kernel, padding=1, groups=mask.shape[1])
# #             eroded = F.conv2d(mask, kernel, padding=1, groups=mask.shape[1])
# #             boundaries = (dilated > 0).float() - (eroded >= 9).float()
# #             return boundaries.clamp(0, 1)
        
# #         pred_boundaries = get_boundaries(pred_mask)
# #         target_boundaries = get_boundaries(target_mask)
        
# #         return F.mse_loss(pred_boundaries, target_boundaries)
    
# #     def forward(self, pred_fluorescence, target_fluorescence):
# #         """Calculate morphological loss as sum of all components"""
# #         pred_mask = self.get_binary_mask(pred_fluorescence)
# #         target_mask = self.get_binary_mask(target_fluorescence)
        
# #         # Calculate all loss components
# #         dice_loss_val = self.dice_loss(pred_mask, target_mask)
# #         iou_loss_val = self.iou_loss(pred_mask, target_mask)
# #         boundary_loss_val = self.boundary_loss(pred_mask, target_mask)
        
# #         # Simply add them together
# #         total_morphological_loss = dice_loss_val + iou_loss_val + boundary_loss_val
        
# #         return total_morphological_loss


# # class BrownianBridgeModel(nn.Module):
# #     def __init__(self, model_config):
# #         super().__init__()
# #         self.model_config = model_config
# #         # model hyperparameters
# #         model_params = model_config.BB.params
# #         self.num_timesteps = model_params.num_timesteps
# #         self.mt_type = model_params.mt_type
# #         self.max_var = model_params.max_var if model_params.__contains__("max_var") else 1
# #         self.eta = model_params.eta if model_params.__contains__("eta") else 1
# #         self.skip_sample = model_params.skip_sample
# #         self.sample_type = model_params.sample_type
# #         self.sample_step = model_params.sample_step
# #         self.steps = None
# #         self.register_schedule()

# #         # loss and objective
# #         self.loss_type = model_params.loss_type
# #         self.objective = model_params.objective

# #         # UNet
# #         self.image_size = model_params.UNetParams.image_size
# #         self.channels = model_params.UNetParams.in_channels
# #         self.condition_key = model_params.UNetParams.condition_key

# #         self.denoise_fn = UNetModel(**vars(model_params.UNetParams))
        
# #         # Morphological loss configuration
# #         self.use_morphological_loss = getattr(model_params, 'use_morphological_loss', False)
# #         self.morphological_weight = getattr(model_params, 'morphological_weight', 0.3)
        
# #         if self.use_morphological_loss:
# #             self.morphological_loss = MorphologicalLoss(
# #                 threshold_value=getattr(model_params, 'morphology_threshold', 0.0)
# #             )

# #     def register_schedule(self):
# #         T = self.num_timesteps

# #         if self.mt_type == "linear":
# #             m_min, m_max = 0.001, 0.999
# #             m_t = np.linspace(m_min, m_max, T)
# #         elif self.mt_type == "sin":
# #             m_t = 1.0075 ** np.linspace(0, T, T)
# #             m_t = m_t / m_t[-1]
# #             m_t[-1] = 0.999
# #         else:
# #             raise NotImplementedError
# #         m_tminus = np.append(0, m_t[:-1])

# #         variance_t = 2. * (m_t - m_t ** 2) * self.max_var
# #         variance_tminus = np.append(0., variance_t[:-1])
# #         variance_t_tminus = variance_t - variance_tminus * ((1. - m_t) / (1. - m_tminus)) ** 2
# #         posterior_variance_t = variance_t_tminus * variance_tminus / variance_t

# #         to_torch = partial(torch.tensor, dtype=torch.float32)
# #         self.register_buffer('m_t', to_torch(m_t))
# #         self.register_buffer('m_tminus', to_torch(m_tminus))
# #         self.register_buffer('variance_t', to_torch(variance_t))
# #         self.register_buffer('variance_tminus', to_torch(variance_tminus))
# #         self.register_buffer('variance_t_tminus', to_torch(variance_t_tminus))
# #         self.register_buffer('posterior_variance_t', to_torch(posterior_variance_t))

# #         if self.skip_sample:
# #             if self.sample_type == 'linear':
# #                 midsteps = torch.arange(self.num_timesteps - 1, 1,
# #                                         step=-((self.num_timesteps - 1) / (self.sample_step - 2))).long()
# #                 self.steps = torch.cat((midsteps, torch.Tensor([1, 0]).long()), dim=0)
# #             elif self.sample_type == 'cosine':
# #                 steps = np.linspace(start=0, stop=self.num_timesteps, num=self.sample_step + 1)
# #                 steps = (np.cos(steps / self.num_timesteps * np.pi) + 1.) / 2. * self.num_timesteps
# #                 self.steps = torch.from_numpy(steps)
# #         else:
# #             self.steps = torch.arange(self.num_timesteps-1, -1, -1)

# #     def apply(self, weight_init):
# #         self.denoise_fn.apply(weight_init)
# #         return self

# #     def get_parameters(self):
# #         return self.denoise_fn.parameters()

# #     def forward(self, x, y, context=None):
# #         if self.condition_key == "nocond":
# #             context = None
# #         else:
# #             context = y if context is None else context
# #         b, c, h, w, device, img_size, = *x.shape, x.device, self.image_size
# #         # print(h,w, img_size)
# #         assert h == img_size and w == img_size, f'height and width of image must be {img_size}'
# #         t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
# #         return self.p_losses(x, y, context, t)

# #     def p_losses(self, x0, y, context, t, noise=None):
# #         """
# #         model loss with morphological fidelity
# #         :param x0: encoded x_ori, E(x_ori) = x0 (fluorescence)
# #         :param y: encoded y_ori, E(y_ori) = y (brightfield)
# #         :param context: conditioning context
# #         :param t: timestep
# #         :param noise: Standard Gaussian Noise
# #         :return: loss
# #         """
# #         b, c, h, w = x0.shape
# #         noise = default(noise, lambda: torch.randn_like(x0))

# #         x_t, objective = self.q_sample(x0, y, t, noise)
# #         objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)

# #         # Basic reconstruction loss
# #         if self.loss_type == 'l1':
# #             recloss = (objective - objective_recon).abs().mean()
# #         elif self.loss_type == 'l2':
# #             recloss = F.mse_loss(objective, objective_recon)
# #         else:
# #             raise NotImplementedError()

# #         # Reconstruct x0 for morphological loss
# #         x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon)
        
# #         # Total loss starts with reconstruction loss
# #         total_loss = recloss
# #         loss_dict = {
# #             "recon_loss": recloss.item()
# #         }
        
# #         # Add morphological loss if enabled
# #         if self.use_morphological_loss and self.morphological_weight > 0:
# #             morphological_loss = self.morphological_loss(x0_recon, x0)
# #             total_loss += self.morphological_weight * morphological_loss
# #             loss_dict["morphological_loss"] = morphological_loss.item()

# #         log_dict = {
# #             "loss": total_loss,
# #             "x0_recon": x0_recon,
# #             "loss_components": loss_dict
# #         }
# #         return total_loss, log_dict

# #     def q_sample(self, x0, y, t, noise=None):
# #         noise = default(noise, lambda: torch.randn_like(x0))
# #         m_t = extract(self.m_t, t, x0.shape)
# #         var_t = extract(self.variance_t, t, x0.shape)
# #         sigma_t = torch.sqrt(var_t)

# #         if self.objective == 'grad':
# #             objective = m_t * (y - x0) + sigma_t * noise
# #         elif self.objective == 'noise':
# #             objective = noise
# #         elif self.objective == 'ysubx':
# #             objective = y - x0
# #         else:
# #             raise NotImplementedError()

# #         return (
# #             (1. - m_t) * x0 + m_t * y + sigma_t * noise,
# #             objective
# #         )

# #     def predict_x0_from_objective(self, x_t, y, t, objective_recon):
# #         if self.objective == 'grad':
# #             x0_recon = x_t - objective_recon
# #         elif self.objective == 'noise':
# #             m_t = extract(self.m_t, t, x_t.shape)
# #             var_t = extract(self.variance_t, t, x_t.shape)
# #             sigma_t = torch.sqrt(var_t)
# #             x0_recon = (x_t - m_t * y - sigma_t * objective_recon) / (1. - m_t)
# #         elif self.objective == 'ysubx':
# #             x0_recon = y - objective_recon
# #         else:
# #             raise NotImplementedError
# #         return x0_recon

# #     @torch.no_grad()
# #     def q_sample_loop(self, x0, y):
# #         imgs = [x0]
# #         for i in tqdm(range(self.num_timesteps), desc='q sampling loop', total=self.num_timesteps):
# #             t = torch.full((y.shape[0],), i, device=x0.device, dtype=torch.long)
# #             img, _ = self.q_sample(x0, y, t)
# #             imgs.append(img)
# #         return imgs

# #     @torch.no_grad()
# #     def p_sample(self, x_t, y, context, i, clip_denoised=False):
# #         b, *_, device = *x_t.shape, x_t.device
# #         if self.steps[i] == 0:
# #             t = torch.full((x_t.shape[0],), self.steps[i], device=x_t.device, dtype=torch.long)
# #             objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)
# #             x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon=objective_recon)
# #             if clip_denoised:
# #                 x0_recon.clamp_(-1., 1.)
# #             return x0_recon, x0_recon
# #         else:
# #             t = torch.full((x_t.shape[0],), self.steps[i], device=x_t.device, dtype=torch.long)
# #             n_t = torch.full((x_t.shape[0],), self.steps[i+1], device=x_t.device, dtype=torch.long)

# #             objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)
# #             x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon=objective_recon)
# #             if clip_denoised:
# #                 x0_recon.clamp_(-1., 1.)

# #             m_t = extract(self.m_t, t, x_t.shape)
# #             m_nt = extract(self.m_t, n_t, x_t.shape)
# #             var_t = extract(self.variance_t, t, x_t.shape)
# #             var_nt = extract(self.variance_t, n_t, x_t.shape)
# #             sigma2_t = (var_t - var_nt * (1. - m_t) ** 2 / (1. - m_nt) ** 2) * var_nt / var_t
# #             sigma_t = torch.sqrt(sigma2_t) * self.eta

# #             noise = torch.randn_like(x_t)
# #             x_tminus_mean = (1. - m_nt) * x0_recon + m_nt * y + torch.sqrt((var_nt - sigma2_t) / var_t) * \
# #                             (x_t - (1. - m_t) * x0_recon - m_t * y)

# #             return x_tminus_mean + sigma_t * noise, x0_recon

# #     @torch.no_grad()
# #     def p_sample_loop(self, y, context=None, clip_denoised=True, sample_mid_step=False):
# #         if self.condition_key == "nocond":
# #             context = None
# #         else:
# #             context = y if context is None else context

# #         if sample_mid_step:
# #             imgs, one_step_imgs = [y], []
# #             for i in tqdm(range(len(self.steps)), desc=f'sampling loop time step', total=len(self.steps)):
# #                 img, x0_recon = self.p_sample(x_t=imgs[-1], y=y, context=context, i=i, clip_denoised=clip_denoised)
# #                 imgs.append(img)
# #                 one_step_imgs.append(x0_recon)
# #             return imgs, one_step_imgs
# #         else:
# #             img = y
# #             for i in tqdm(range(len(self.steps)), desc=f'sampling loop time step', total=len(self.steps)):
# #                 img, _ = self.p_sample(x_t=img, y=y, context=context, i=i, clip_denoised=clip_denoised)
# #             return img

# #     @torch.no_grad()
# #     def sample(self, y, context=None, clip_denoised=True, sample_mid_step=False):
# #         return self.p_sample_loop(y, context, clip_denoised, sample_mid_step)


# class BrownianBridgeModel(nn.Module):
#     def __init__(self, model_config):
#         super().__init__()
#         self.model_config = model_config
        
#         # model hyperparameters
#         model_params = model_config.BB.params
#         self.num_timesteps = model_params.num_timesteps
#         self.mt_type = model_params.mt_type
#         self.max_var = model_params.max_var if model_params.__contains__("max_var") else 1
#         self.eta = model_params.eta if model_params.__contains__("eta") else 1
#         self.skip_sample = model_params.skip_sample
#         self.sample_type = model_params.sample_type
#         self.sample_step = model_params.sample_step
#         self.steps = None
#         self.register_schedule()

#         # loss and objective
#         self.loss_type = model_params.loss_type
#         self.objective = model_params.objective

#         # UNet
#         self.image_size = model_params.UNetParams.image_size
#         self.channels = model_params.UNetParams.in_channels
#         self.condition_key = model_params.UNetParams.condition_key

#         # Depth conditioning parameters
#         self.use_depth_conditioning = getattr(model_params, 'use_depth_conditioning', True)
        
#         self.denoise_fn = UNetModel(**vars(model_params.UNetParams))

#     def register_schedule(self):
#         T = self.num_timesteps

#         if self.mt_type == "linear":
#             m_min, m_max = 0.001, 0.999
#             m_t = np.linspace(m_min, m_max, T)
#         elif self.mt_type == "sin":
#             m_t = 1.0075 ** np.linspace(0, T, T)
#             m_t = m_t / m_t[-1]
#             m_t[-1] = 0.999
#         else:
#             raise NotImplementedError
#         m_tminus = np.append(0, m_t[:-1])

#         variance_t = 2. * (m_t - m_t ** 2) * self.max_var
#         variance_tminus = np.append(0., variance_t[:-1])
#         variance_t_tminus = variance_t - variance_tminus * ((1. - m_t) / (1. - m_tminus)) ** 2
#         posterior_variance_t = variance_t_tminus * variance_tminus / variance_t

#         to_torch = partial(torch.tensor, dtype=torch.float32)
#         self.register_buffer('m_t', to_torch(m_t))
#         self.register_buffer('m_tminus', to_torch(m_tminus))
#         self.register_buffer('variance_t', to_torch(variance_t))
#         self.register_buffer('variance_tminus', to_torch(variance_tminus))
#         self.register_buffer('variance_t_tminus', to_torch(variance_t_tminus))
#         self.register_buffer('posterior_variance_t', to_torch(posterior_variance_t))

#         if self.skip_sample:
#             if self.sample_type == 'linear':
#                 midsteps = torch.arange(self.num_timesteps - 1, 1,
#                                         step=-((self.num_timesteps - 1) / (self.sample_step - 2))).long()
#                 self.steps = torch.cat((midsteps, torch.Tensor([1, 0]).long()), dim=0)
#             elif self.sample_type == 'cosine':
#                 steps = np.linspace(start=0, stop=self.num_timesteps, num=self.sample_step + 1)
#                 steps = (np.cos(steps / self.num_timesteps * np.pi) + 1.) / 2. * self.num_timesteps
#                 self.steps = torch.from_numpy(steps)
#         else:
#             self.steps = torch.arange(self.num_timesteps-1, -1, -1)

#     def prepare_depth_map(self, depth_map, target_size):
#         """
#         Prepare depth map for concatenation with brightfield
        
#         Args:
#             depth_map: (B, 1, H, W) or (B, H, W) depth map from Depth Anything
#             target_size: tuple (H, W) target size to match brightfield
        
#         Returns:
#             depth_prepared: (B, 1, target_H, target_W) normalized depth map
#         """
#         if len(depth_map.shape) == 3:
#             depth_map = depth_map.unsqueeze(1)  # Add channel dimension: (B, H, W) -> (B, 1, H, W)
        
#         # Resize to match target size if needed
#         if depth_map.shape[-2:] != target_size:
#             depth_map = F.interpolate(
#                 depth_map,
#                 size=target_size,
#                 mode='bilinear',
#                 align_corners=False
#             )
        
#         # Normalize depth map to [0, 1] per sample in batch
#         B, C, H, W = depth_map.shape
#         depth_flat = depth_map.view(B, C, -1)
#         depth_min = depth_flat.min(dim=-1, keepdim=True)[0].unsqueeze(-1)
#         depth_max = depth_flat.max(dim=-1, keepdim=True)[0].unsqueeze(-1)
#         depth_normalized = (depth_map.view(B, C, -1) - depth_min) / (depth_max - depth_min + 1e-8)
#         depth_normalized = depth_normalized.view(B, C, H, W)
        
#         return depth_normalized

#     def create_depth_conditioned_context(self, brightfield, depth_map):
#         """
#         Create context by concatenating brightfield with depth map
        
#         Args:
#             brightfield: (B, 3, H, W) brightfield image
#             depth_map: (B, 1, H, W) depth map
            
#         Returns:
#             context: (B, 4, H, W) concatenated brightfield + depth
#         """
#         # Prepare depth map
#         target_size = brightfield.shape[-2:]  # Get H, W
#         depth_prepared = self.prepare_depth_map(depth_map, target_size)
        
#         # Simple concatenation along channel dimension
#         # brightfield: (B, 3, H, W) + depth: (B, 1, H, W) = (B, 4, H, W)
#         context = torch.cat([brightfield, depth_prepared], dim=1)
        
#         return context

#     def apply(self, weight_init):
#         self.denoise_fn.apply(weight_init)
#         return self

#     def get_parameters(self):
#         return self.denoise_fn.parameters()

#     def forward(self, x, y, context=None, depth_map=None):
#         """
#         Forward pass with simplified depth conditioning
        
#         Args:
#             x: target fluorescence image (B, 3, H, W)
#             y: source brightfield image (B, 3, H, W)  
#             context: additional context (will be overridden if depth_map provided)
#             depth_map: depth map from Depth Anything (B, 1, H, W) or (B, H, W)
#         """
#         if self.condition_key == "nocond":
#             context = None
#         else:
#             # Create depth-conditioned context if depth map is provided
#             if self.use_depth_conditioning and depth_map is not None:
#                 context = self.create_depth_conditioned_context(y, depth_map)
#             else:
#                 context = y if context is None else context
            
#         b, c, h, w, device, img_size = *x.shape, x.device, self.image_size
#         assert h == img_size and w == img_size, f'height and width of image must be {img_size}'
#         t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
#         return self.p_losses(x, y, context, t)

#     def p_losses(self, x0, y, context, t, noise=None):
#         """
#         Model loss with simplified depth conditioning
#         """
#         b, c, h, w = x0.shape
#         noise = default(noise, lambda: torch.randn_like(x0))

#         x_t, objective = self.q_sample(x0, y, t, noise)
#         objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)

#         if self.loss_type == 'l1':
#             recloss = (objective - objective_recon).abs().mean()
#         elif self.loss_type == 'l2':
#             recloss = F.mse_loss(objective, objective_recon)
#         else:
#             raise NotImplementedError()

#         x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon)
#         log_dict = {
#             "loss": recloss,
#             "x0_recon": x0_recon
#         }
#         return recloss, log_dict

#     def q_sample(self, x0, y, t, noise=None):
#         """
#         Forward diffusion process (unchanged from original)
#         """
#         noise = default(noise, lambda: torch.randn_like(x0))
#         m_t = extract(self.m_t, t, x0.shape)
#         var_t = extract(self.variance_t, t, x0.shape)
#         sigma_t = torch.sqrt(var_t)

#         if self.objective == 'grad':
#             objective = m_t * (y - x0) + sigma_t * noise
#         elif self.objective == 'noise':
#             objective = noise
#         elif self.objective == 'ysubx':
#             objective = y - x0
#         else:
#             raise NotImplementedError()

#         return (
#             (1. - m_t) * x0 + m_t * y + sigma_t * noise,
#             objective
#         )

#     def predict_x0_from_objective(self, x_t, y, t, objective_recon):
#         if self.objective == 'grad':
#             x0_recon = x_t - objective_recon
#         elif self.objective == 'noise':
#             m_t = extract(self.m_t, t, x_t.shape)
#             var_t = extract(self.variance_t, t, x_t.shape)
#             sigma_t = torch.sqrt(var_t)
#             x0_recon = (x_t - m_t * y - sigma_t * objective_recon) / (1. - m_t)
#         elif self.objective == 'ysubx':
#             x0_recon = y - objective_recon
#         else:
#             raise NotImplementedError
#         return x0_recon

#     @torch.no_grad()
#     def q_sample_loop(self, x0, y, depth_map=None):
#         imgs = [x0]
#         # Create context once for the entire loop
#         if self.use_depth_conditioning and depth_map is not None:
#             context = self.create_depth_conditioned_context(y, depth_map)
#         else:
#             context = y
                
#         for i in tqdm(range(self.num_timesteps), desc='q sampling loop', total=self.num_timesteps):
#             t = torch.full((y.shape[0],), i, device=x0.device, dtype=torch.long)
#             img, _ = self.q_sample(x0, y, t)
#             imgs.append(img)
#         return imgs

#     @torch.no_grad()
#     def p_sample(self, x_t, y, context, i, clip_denoised=False):
#         b, *_, device = *x_t.shape, x_t.device
#         if self.steps[i] == 0:
#             t = torch.full((x_t.shape[0],), self.steps[i], device=x_t.device, dtype=torch.long)
#             objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)
#             x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon=objective_recon)
#             if clip_denoised:
#                 x0_recon.clamp_(-1., 1.)
#             return x0_recon, x0_recon
#         else:
#             t = torch.full((x_t.shape[0],), self.steps[i], device=x_t.device, dtype=torch.long)
#             n_t = torch.full((x_t.shape[0],), self.steps[i+1], device=x_t.device, dtype=torch.long)

#             objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)
#             x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon=objective_recon)
#             if clip_denoised:
#                 x0_recon.clamp_(-1., 1.)

#             m_t = extract(self.m_t, t, x_t.shape)
#             m_nt = extract(self.m_t, n_t, x_t.shape)
#             var_t = extract(self.variance_t, t, x_t.shape)
#             var_nt = extract(self.variance_t, n_t, x_t.shape)
#             sigma2_t = (var_t - var_nt * (1. - m_t) ** 2 / (1. - m_nt) ** 2) * var_nt / var_t
#             sigma_t = torch.sqrt(sigma2_t) * self.eta

#             noise = torch.randn_like(x_t)
#             x_tminus_mean = (1. - m_nt) * x0_recon + m_nt * y + torch.sqrt((var_nt - sigma2_t) / var_t) * \
#                             (x_t - (1. - m_t) * x0_recon - m_t * y)

#             return x_tminus_mean + sigma_t * noise, x0_recon

#     @torch.no_grad()
#     def p_sample_loop(self, y, context=None, clip_denoised=True, sample_mid_step=False):
#         if self.condition_key == "nocond":
#             context = None
#         else:
#             context = y if context is None else context

#         if sample_mid_step:
#             imgs, one_step_imgs = [y], []
#             for i in tqdm(range(len(self.steps)), desc=f'sampling loop time step', total=len(self.steps)):
#                 img, x0_recon = self.p_sample(x_t=imgs[-1], y=y, context=context, i=i, clip_denoised=clip_denoised)
#                 imgs.append(img)
#                 one_step_imgs.append(x0_recon)
#             return imgs, one_step_imgs
#         else:
#             img = y
#             for i in tqdm(range(len(self.steps)), desc=f'sampling loop time step', total=len(self.steps)):
#                 img, _ = self.p_sample(x_t=img, y=y, context=context, i=i, clip_denoised=clip_denoised)
#             return img

#     @torch.no_grad()
#     def sample(self, y, context=None, clip_denoised=True, sample_mid_step=False, depth_map=None):
#         """
#         Sample with simplified depth conditioning
        
#         Args:
#             y: brightfield image
#             context: additional context (will be overridden if depth_map provided)
#             clip_denoised: whether to clip denoised output
#             sample_mid_step: whether to return intermediate steps
#             depth_map: depth map for conditioning
#         """
#         # Create depth-conditioned context for sampling
#         if self.use_depth_conditioning and depth_map is not None:
#             context = self.create_depth_conditioned_context(y, depth_map)
        
#         return self.p_sample_loop(y, context, clip_denoised, sample_mid_step)