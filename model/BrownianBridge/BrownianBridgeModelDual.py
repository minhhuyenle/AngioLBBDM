# import pdb

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from functools import partial
# from tqdm.autonotebook import tqdm
# import numpy as np

# from model.utils import extract, default
# from model.BrownianBridge.base.modules.diffusionmodules.openaimodel import UNetModel
# from model.BrownianBridge.base.modules.encoders.modules import SpatialRescaler


# class BrownianBridgeModelDual(nn.Module):
#    def __init__(self, model_config):
#        super().__init__()
#        self.model_config = model_config
#        # model hyperparameters
#        model_params = model_config.BB.params
#        self.num_timesteps = model_params.num_timesteps
#        self.mt_type = model_params.mt_type
#        self.max_var = model_params.max_var if model_params.__contains__("max_var") else 1
#        self.eta = model_params.eta if model_params.__contains__("eta") else 1
#        self.skip_sample = model_params.skip_sample
#        self.sample_type = model_params.sample_type
#        self.sample_step = model_params.sample_step
#        self.steps = None
#        self.register_schedule()

#        # loss and objective
#        self.loss_type = model_params.loss_type
#        self.objective = model_params.objective

#        # UNet
#        self.image_size = model_params.UNetParams.image_size
#        self.channels = model_params.UNetParams.in_channels
#        self.condition_key = model_params.UNetParams.condition_key

#        # Dual approximator networks
#        self.denoise_fn = UNetModel(**vars(model_params.UNetParams))  # εθ
#        self.noise_fn = UNetModel(**vars(model_params.UNetParams))    # Zφ

#    def register_schedule(self):
#        T = self.num_timesteps

#        if self.mt_type == "linear":
#            m_min, m_max = 0.001, 0.999
#            m_t = np.linspace(m_min, m_max, T)
#        elif self.mt_type == "sin":
#            m_t = 1.0075 ** np.linspace(0, T, T)
#            m_t = m_t / m_t[-1]
#            m_t[-1] = 0.999
#        else:
#            raise NotImplementedError
#        m_tminus = np.append(0, m_t[:-1])

#        variance_t = 2. * (m_t - m_t ** 2) * self.max_var
#        variance_tminus = np.append(0., variance_t[:-1])
#        variance_t_tminus = variance_t - variance_tminus * ((1. - m_t) / (1. - m_tminus)) ** 2
#        posterior_variance_t = variance_t_tminus * variance_tminus / variance_t

#        to_torch = partial(torch.tensor, dtype=torch.float32)
#        self.register_buffer('m_t', to_torch(m_t))
#        self.register_buffer('m_tminus', to_torch(m_tminus))
#        self.register_buffer('variance_t', to_torch(variance_t))
#        self.register_buffer('variance_tminus', to_torch(variance_tminus))
#        self.register_buffer('variance_t_tminus', to_torch(variance_t_tminus))
#        self.register_buffer('posterior_variance_t', to_torch(posterior_variance_t))

#        if self.skip_sample:
#            if self.sample_type == 'linear':
#                midsteps = torch.arange(self.num_timesteps - 1, 1,
#                                        step=-((self.num_timesteps - 1) / (self.sample_step - 2))).long()
#                self.steps = torch.cat((midsteps, torch.Tensor([1, 0]).long()), dim=0)
#            elif self.sample_type == 'cosine':
#                steps = np.linspace(start=0, stop=self.num_timesteps, num=self.sample_step + 1)
#                steps = (np.cos(steps / self.num_timesteps * np.pi) + 1.) / 2. * self.num_timesteps
#                self.steps = torch.from_numpy(steps)
#        else:
#            self.steps = torch.arange(self.num_timesteps-1, -1, -1)

#    def apply(self, weight_init):
#        self.denoise_fn.apply(weight_init)
#        self.noise_fn.apply(weight_init)
#        return self

#    def get_parameters(self):
#        return list(self.denoise_fn.parameters()) + list(self.noise_fn.parameters())

#    def forward(self, x, y, context=None):
#        if self.condition_key == "nocond":
#            context = None
#        else:
#            context = y if context is None else context
#        b, c, h, w, device, img_size, = *x.shape, x.device, self.image_size
#        assert h == img_size and w == img_size, f'height and width of image must be {img_size}'
#        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
#        return self.p_losses(x, y, context, t)

#    def p_losses(self, x0, y, context, t, noise=None):
#        b, c, h, w = x0.shape
#        noise = default(noise, lambda: torch.randn_like(x0))

#        x_t, objective = self.q_sample(x0, y, t, noise)
#        objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)
#        noise_recon = self.noise_fn(x_t, timesteps=t, context=context)

#        if self.loss_type == 'l1':
#            content_loss = (objective - objective_recon).abs().mean()
#            noise_loss = (noise - noise_recon).abs().mean()
#        elif self.loss_type == 'l2':
#            content_loss = F.mse_loss(objective, objective_recon)
#            noise_loss = F.mse_loss(noise, noise_recon)
#        else:
#            raise NotImplementedError()

#        total_loss = content_loss + noise_loss

#        x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon)
#        log_dict = {
#            "loss": total_loss,
#            "content_loss": content_loss,
#            "noise_loss": noise_loss,
#            "x0_recon": x0_recon
#        }
#        return total_loss, log_dict

#    def q_sample(self, x0, y, t, noise=None):
#        noise = default(noise, lambda: torch.randn_like(x0))
#        m_t = extract(self.m_t, t, x0.shape)
#        var_t = extract(self.variance_t, t, x0.shape)
#        sigma_t = torch.sqrt(var_t)

#        if self.objective == 'grad':
#            objective = m_t * (y - x0) + sigma_t * noise
#        elif self.objective == 'noise':
#            objective = noise
#        elif self.objective == 'ysubx':
#            objective = y - x0
#        else:
#            raise NotImplementedError()

#        return (
#            (1. - m_t) * x0 + m_t * y + sigma_t * noise,
#            objective
#        )

#    def predict_x0_from_objective(self, x_t, y, t, objective_recon):
#        if self.objective == 'grad':
#            x0_recon = x_t - objective_recon
#        elif self.objective == 'noise':
#            m_t = extract(self.m_t, t, x_t.shape)
#            var_t = extract(self.variance_t, t, x_t.shape)
#            sigma_t = torch.sqrt(var_t)
#            x0_recon = (x_t - m_t * y - sigma_t * objective_recon) / (1. - m_t)
#        elif self.objective == 'ysubx':
#            x0_recon = y - objective_recon
#        else:
#            raise NotImplementedError
#        return x0_recon

#    @torch.no_grad()
#    def q_sample_loop(self, x0, y):
#        imgs = [x0]
#        for i in tqdm(range(self.num_timesteps), desc='q sampling loop', total=self.num_timesteps):
#            t = torch.full((y.shape[0],), i, device=x0.device, dtype=torch.long)
#            img, _ = self.q_sample(x0, y, t)
#            imgs.append(img)
#        return imgs

#    @torch.no_grad()
#    def p_sample(self, x_t, y, context, i, clip_denoised=False):
#        b, *_, device = *x_t.shape, x_t.device
       
#        if self.steps[i] == 0:
#            t = torch.full((x_t.shape[0],), self.steps[i], device=x_t.device, dtype=torch.long)
#            x0_hat = x_t - self.denoise_fn(x_t, timesteps=t, context=context)
#            if clip_denoised:
#                x0_hat.clamp_(-1., 1.)
#            return x0_hat, x0_hat
#        else:
#            t = torch.full((x_t.shape[0],), self.steps[i], device=x_t.device, dtype=torch.long)
           
#            # Algorithm 3: Line 3
#            x0_hat = x_t - self.denoise_fn(x_t, timesteps=t, context=context)
#            if clip_denoised:
#                x0_hat.clamp_(-1., 1.)
           
#            # Algorithm 3: Line 4
#            if i == 0:  # t == T
#                z_hat = torch.randn_like(x_t)
#            else:
#                z_hat = self.noise_fn(x_t, timesteps=t, context=context)
           
#            # Algorithm 3: Lines 5-8
#            t_norm = self.steps[i] / self.num_timesteps
#            t_minus_1_norm = self.steps[i+1] / self.num_timesteps
           
#            B_t = torch.sqrt(t_norm * (1 - t_norm))
#            B_t_minus_1 = torch.sqrt(t_minus_1_norm * (1 - t_minus_1_norm))
           
#            # Line 5: x̂t = (1-t/T)x̂0 + (t/T)y + B(t)ẑ
#            x_t_hat = (1 - t_norm) * x0_hat + t_norm * y + B_t * z_hat
           
#            # Line 6: x̂t-1 = (1-(t-1)/T)x̂0 + ((t-1)/T)y + B(t-1)ẑ
#            x_t_minus_1_hat = (1 - t_minus_1_norm) * x0_hat + t_minus_1_norm * y + B_t_minus_1 * z_hat
           
#            # Line 7: U terms
#            U_t_plus_1 = x_t_hat - y
#            U_t = x_t_minus_1_hat - y
           
#            # Line 8: Deterministic update
#            t_step = float(self.steps[i])
#            x_t_minus_1 = (1 - 1/t_step) * x_t + (1/t_step) * y - U_t_plus_1 + (1 + 1/t_step) * U_t
           
#            return x_t_minus_1, x0_hat

#    @torch.no_grad()
#    def p_sample_loop(self, y, context=None, clip_denoised=True, sample_mid_step=False):
#        if self.condition_key == "nocond":
#            context = None
#        else:
#            context = y if context is None else context

#        if sample_mid_step:
#            imgs, one_step_imgs = [y], []
#            for i in tqdm(range(len(self.steps)), desc=f'sampling loop time step', total=len(self.steps)):
#                img, x0_recon = self.p_sample(x_t=imgs[-1], y=y, context=context, i=i, clip_denoised=clip_denoised)
#                imgs.append(img)
#                one_step_imgs.append(x0_recon)
#            return imgs, one_step_imgs
#        else:
#            img = y
#            for i in tqdm(range(len(self.steps)), desc=f'sampling loop time step', total=len(self.steps)):
#                img, _ = self.p_sample(x_t=img, y=y, context=context, i=i, clip_denoised=clip_denoised)
#            return img

#    @torch.no_grad()
#    def sample(self, y, context=None, clip_denoised=True, sample_mid_step=False):
#        return self.p_sample_loop(y, context, clip_denoised, sample_mid_step)

import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from tqdm.autonotebook import tqdm
import numpy as np

from model.utils import extract, default
from model.BrownianBridge.base.modules.diffusionmodules.openaimodel import UNetModel


class BrownianBridgeModelDual(nn.Module):
    def __init__(self, model_config):
        super().__init__()
        self.model_config = model_config
        model_params = model_config.BB.params
        self.num_timesteps = model_params.num_timesteps
        self.sample_step = model_params.sample_step
        self.loss_type = model_params.loss_type
        
        # Dual approximator networks
        self.denoise_fn = UNetModel(**vars(model_params.UNetParams))  # εθ - forward approximator
        self.noise_fn = UNetModel(**vars(model_params.UNetParams))    # Zφ - reverse approximator
        
        self.condition_key = model_params.UNetParams.condition_key
        self.register_schedule()

    def register_schedule(self):
        # Simple linear schedule for B(t) = sqrt(t(1-t)/T)
        T = self.num_timesteps
        if hasattr(self.model_config.BB.params, 'sample_step'):
            # Create sampling steps (for fewer steps during inference)
            steps = torch.linspace(T-1, 0, self.sample_step).long()
            self.register_buffer('steps', steps)
        else:
            steps = torch.arange(T-1, -1, -1)
            self.register_buffer('steps', steps)

    def apply(self, weight_init):
        self.denoise_fn.apply(weight_init)
        self.noise_fn.apply(weight_init)
        return self

    def get_parameters(self):
        return list(self.denoise_fn.parameters()) + list(self.noise_fn.parameters())

    def forward(self, x, y, context=None):
        """Original forward method for simultaneous training (backward compatibility)"""
        if self.condition_key == "nocond":
            context = None
        else:
            context = y if context is None else context
            
        b = x.shape[0]
        device = x.device
        
        # Sample timestep uniformly
        t = torch.randint(1, self.num_timesteps + 1, (b,), device=device).long()
        
        return self.p_losses(x, y, context, t)

    def train_forward_only(self, x, y, context=None):
        """Train only forward network (εθ)"""
        if self.condition_key == "nocond":
            context = None
        else:
            context = y if context is None else context
            
        b = x.shape[0]
        device = x.device
        t = torch.randint(1, self.num_timesteps + 1, (b,), device=device).long()
        
        return self._forward_loss_only(x, y, context, t)

    def train_reverse_only(self, x, y, context=None):
        """Train only reverse network (Zφ)"""
        if self.condition_key == "nocond":
            context = None
        else:
            context = y if context is None else context
            
        b = x.shape[0]
        device = x.device
        t = torch.randint(1, self.num_timesteps + 1, (b,), device=device).long()
        
        return self._reverse_loss_only(x, y, context, t)

    def p_losses(self, x0, y, context, t):
        """Original simultaneous training method"""
        b = x0.shape[0]
        
        # Sample noise for both networks
        epsilon = torch.randn_like(x0)  # ε ~ N(0,I) for forward network
        z = torch.randn_like(x0)        # z ~ N(0,I) for reverse network
        
        # Forward diffusion: xt = (1-t/T)x0 + (t/T)y + B(t)ε
        t_norm = t.float() / self.num_timesteps
        t_norm = t_norm.view(-1, 1, 1, 1)
        B_t = torch.sqrt(t_norm * (1.0 - t_norm) + 1e-8)
        
        # Create noisy samples (same process for both networks)
        x_t_forward = (1.0 - t_norm) * x0 + t_norm * y + B_t * epsilon
        x_t_reverse = (1.0 - t_norm) * x0 + t_norm * y + B_t * z
        
        # Forward network: predict (xt - x0)
        forward_pred = self.denoise_fn(x_t_forward, timesteps=t, context=context)
        forward_target = x_t_forward - x0
        
        # Reverse network: predict z directly  
        reverse_pred = self.noise_fn(x_t_reverse, timesteps=t, context=context)
        reverse_target = z
        
        # Compute losses
        if self.loss_type == 'l1':
            forward_loss = (forward_target - forward_pred).abs().mean()
            reverse_loss = (reverse_target - reverse_pred).abs().mean()
        elif self.loss_type == 'l2':
            forward_loss = F.mse_loss(forward_pred, forward_target)
            reverse_loss = F.mse_loss(reverse_pred, reverse_target)
        else:
            raise NotImplementedError()

        total_loss = forward_loss + reverse_loss
        
        # For monitoring
        x0_recon = x_t_forward - forward_pred
        
        log_dict = {
            "loss": total_loss,
            "forward_loss": forward_loss,
            "reverse_loss": reverse_loss,
            "x0_recon": x0_recon
        }
        
        return total_loss, log_dict

    def _forward_loss_only(self, x0, y, context, t):
        """Compute loss for forward network only"""
        epsilon = torch.randn_like(x0)
        t_norm = t.float() / self.num_timesteps
        t_norm = t_norm.view(-1, 1, 1, 1)
        B_t = torch.sqrt(t_norm * (1.0 - t_norm) + 1e-8)
        
        x_t = (1.0 - t_norm) * x0 + t_norm * y + B_t * epsilon
        forward_pred = self.denoise_fn(x_t, timesteps=t, context=context)
        forward_target = x_t - x0
        
        if self.loss_type == 'l1':
            forward_loss = (forward_target - forward_pred).abs().mean()
        elif self.loss_type == 'l2':
            forward_loss = F.mse_loss(forward_pred, forward_target)
        else:
            raise NotImplementedError()
        
        log_dict = {
            "loss": forward_loss,
            "forward_loss": forward_loss,
            "x0_recon": x_t - forward_pred
        }
        
        return forward_loss, log_dict

    def _reverse_loss_only(self, x0, y, context, t):
        """Compute loss for reverse network only"""
        z = torch.randn_like(x0)
        t_norm = t.float() / self.num_timesteps
        t_norm = t_norm.view(-1, 1, 1, 1)
        B_t = torch.sqrt(t_norm * (1.0 - t_norm) + 1e-8)
        
        x_t = (1.0 - t_norm) * x0 + t_norm * y + B_t * z
        reverse_pred = self.noise_fn(x_t, timesteps=t, context=context)
        reverse_target = z
        
        if self.loss_type == 'l1':
            reverse_loss = (reverse_target - reverse_pred).abs().mean()
        elif self.loss_type == 'l2':
            reverse_loss = F.mse_loss(reverse_pred, reverse_target)
        else:
            raise NotImplementedError()
        
        log_dict = {
            "loss": reverse_loss,
            "reverse_loss": reverse_loss
        }
        
        return reverse_loss, log_dict

    @torch.no_grad()
    def p_sample(self, x_t, y, context, i):
        """Single sampling step following Algorithm 3"""
        t_step = self.steps[i].item()
        t = torch.full((x_t.shape[0],), t_step, device=x_t.device, dtype=torch.long)
        
        # Line 3: x̂0 = xt - εθ(xt,t)
        x0_hat = x_t - self.denoise_fn(x_t, timesteps=t, context=context)
        x0_hat.clamp_(-1., 1.)
        
        if t_step == 0:
            return x0_hat
        
        # Line 4: Handle noise
        if i == 0:  # t == T, first step
            z_hat = torch.randn_like(x_t)
        else:
            z_hat = self.noise_fn(x_t, timesteps=t, context=context)
        
        # Lines 5-8: Bridge dynamics
        t_norm = float(t_step) / self.num_timesteps
        
        if i + 1 < len(self.steps):
            t_minus_1 = self.steps[i + 1].item()
            t_minus_1_norm = float(t_minus_1) / self.num_timesteps
        else:
            t_minus_1_norm = 0.0
        
        B_t = np.sqrt(t_norm * (1.0 - t_norm) + 1e-8)
        B_t_minus_1 = np.sqrt(t_minus_1_norm * (1.0 - t_minus_1_norm) + 1e-8)
        
        # Line 5: x̂t = (1-t/T)x̂0 + (t/T)y + B(t)ẑ
        x_t_hat = (1 - t_norm) * x0_hat + t_norm * y + B_t * z_hat
        
        # Line 6: x̂t-1 = (1-(t-1)/T)x̂0 + ((t-1)/T)y + B(t-1)ẑ  
        x_t_minus_1_hat = (1 - t_minus_1_norm) * x0_hat + t_minus_1_norm * y + B_t_minus_1 * z_hat
        
        # Line 7: U terms
        U_t_plus_1 = x_t_hat - y
        U_t = x_t_minus_1_hat - y
        
        # Line 8: Deterministic update following Equation (14)
        if t_step > 1:
            x_t_minus_1 = (1 - 1/t_step) * x_t + (1/t_step) * y - U_t_plus_1 + (1 + 1/t_step) * U_t
        else:
            # Special case for t=1 (Equation 15)
            epsilon_pred = self.denoise_fn(y, timesteps=torch.ones(y.shape[0], device=y.device, dtype=torch.long), context=context)
            x_t_minus_1 = y - (1/self.num_timesteps) * epsilon_pred - (1/np.sqrt(self.num_timesteps)) * z_hat
        
        return x_t_minus_1

    @torch.no_grad()
    def p_sample_loop(self, y, context=None, clip_denoised=True):
        """Full sampling loop following Algorithm 3"""
        if self.condition_key == "nocond":
            context = None
        else:
            context = y if context is None else context

        # Start from y (target domain)
        x_t = y.clone()
        
        for i in tqdm(range(len(self.steps)), desc='Sampling'):
            x_t = self.p_sample(x_t, y, context, i)
            if clip_denoised:
                x_t.clamp_(-1., 1.)
        
        return x_t

    @torch.no_grad()
    def sample(self, y, context=None, clip_denoised=True):
        return self.p_sample_loop(y, context, clip_denoised)