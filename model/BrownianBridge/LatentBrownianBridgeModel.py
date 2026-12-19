# import itertools
# import pdb
# import random
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from tqdm.autonotebook import tqdm
# import numpy as np

# from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
# from model.BrownianBridge.base.modules.encoders.modules import SpatialRescaler
# from model.VQGAN.vqgan import VQModel
# #from model.TamingTransformers.taming.models.vqgan import VQModel



# def disabled_train(self, mode=True):
#     """Overwrite model.train with this function to make sure train/eval mode
#     does not change anymore."""
#     return self


# class LatentBrownianBridgeModel(BrownianBridgeModel):
#     def __init__(self, model_config):
#         super().__init__(model_config)

#         print("VQGAN Configuration:")
#         print("=" * 50)
#         vqgan_params = vars(model_config.VQGAN.params)
#         for key, value in vqgan_params.items():
#             print(f"{key}: {value}")
#         print("=" * 50)

#         self.vqgan = VQModel(**vars(model_config.VQGAN.params)).eval()
#         self.vqgan.train = disabled_train
#         for param in self.vqgan.parameters():
#             param.requires_grad = False
#         print(f"load vqgan from {model_config.VQGAN.params.ckpt_path}")

#         self.vqgan1 = VQModel(**vars(model_config.VQGAN.params)).eval()
#         self.vqgan1.train = disabled_train
#         for param in self.vqgan1.parameters():
#             param.requires_grad = False

#         # Condition Stage Model
#         if self.condition_key == 'nocond':
#             self.cond_stage_model = None
#         elif self.condition_key == 'first_stage':
#             self.cond_stage_model = self.vqgan1
#         elif self.condition_key == 'SpatialRescaler':
#             self.cond_stage_model = SpatialRescaler(**vars(model_config.CondStageParams))
#         else:
#             raise NotImplementedError
    
#     def get_ema_net(self):
#         return self

#     def get_parameters(self):
#         if self.condition_key == 'SpatialRescaler':
#             print("get parameters to optimize: SpatialRescaler, UNet")
#             params = itertools.chain(self.denoise_fn.parameters(), self.cond_stage_model.parameters())
#         else:
#             print("get parameters to optimize: UNet")
#             params = self.denoise_fn.parameters()
#         return params

#     def apply(self, weights_init):
#         super().apply(weights_init)
#         if self.cond_stage_model is not None:
#             self.cond_stage_model.apply(weights_init)
#         return self

#     # def forward(self, x, x_cond, context=None):
#     #     with torch.no_grad():
#     #         x_latent = self.encode(x, cond=False)
#     #         # x_cond_latent = self.encode(x_cond, cond=True)
#     #         x_cond_latent = self.get_cond_stage_context(x_cond)
#     #         #print(x_latent)
#     #         #print(x_cond_latent)
#     #     #context = self.get_cond_stage_context(x_cond)
#     #     context = x_cond_latent
#     #     return super().forward(x_latent.detach(), x_cond_latent.detach(), context)

#     # def forward(self, x, x_cond, context=None):
#     #     # --- FIXED FORWARD LOGIC ---
#     #     with torch.no_grad():
#     #         # 1. Encode Target (Fluorescence) -> Latent
#     #         x_latent = self.encode(x, cond=False)
            
#     #         # 2. Encode Condition (Brightfield) -> Latent
#     #         if self.condition_key == 'first_stage':
#     #             # CRITICAL FIX: Use self.encode() for VQGAN conditioning.
#     #             # Do NOT use get_cond_stage_context() here, because vqgan(x) returns an image, not a latent.
#     #             x_cond_latent = self.encode(x_cond, cond=True)
#     #             context = x_cond_latent 
            
#     #         elif self.condition_key == 'SpatialRescaler':
#     #             # For SpatialRescaler, we DO want to run the model directly
#     #             # And we generally want gradients here if we are training the Rescaler
#     #             x_cond_latent = self.get_cond_stage_context(x_cond)
#     #             context = x_cond_latent
            
#     #         else:
#     #             # Fallback / No Condition
#     #             x_cond_latent = None

#     #     # 3. Pass latents to the Brownian Bridge Diffusion process
#     #     return super().forward(x_latent.detach(), x_cond_latent.detach(), context)

#     def forward(self, x, x_cond, context=None):
#         with torch.no_grad():
#             x_latent = self.encode(x, cond=False)
#             x_cond_latent = self.encode(x_cond, cond=True)
#         context = self.get_cond_stage_context(x_cond)
#         return super().forward(x_latent.detach(), x_cond_latent.detach(), context)

#     # def forward(self, x, x_cond, context=None):
#     #     # 1. Encode Target (Fluorescence) using VQGAN
#     #     with torch.no_grad():
#     #         x_latent = self.encode(x, cond=False)

#     #     # 2. Encode Condition (Brightfield)
#     #     if self.condition_key == 'SpatialRescaler':
#     #         # ### FIX 1: ROUTING ###
#     #         # Use SpatialRescaler. Do NOT use torch.no_grad(). Do NOT use self.encode().
#     #         x_cond_latent = self.get_cond_stage_context(x_cond)
#     #         context = x_cond_latent
#     #     else:
#     #         # Use VQGAN (Only for face-to-face tasks)
#     #         with torch.no_grad():
#     #             x_cond_latent = self.encode(x_cond, cond=True)
#     #         context = self.get_cond_stage_context(x_cond)
        
#     #     if self.condition_key == 'SpatialRescaler':
#     #         return super().forward(x_latent.detach(), x_cond_latent, context)
#     #     else:
#     #         return super().forward(x_latent.detach(), x_cond_latent.detach(), context)

#     # def get_cond_stage_context(self, x_cond):
#     #     if self.cond_stage_model is not None:
#     #         context = self.cond_stage_model(x_cond)
#     #         if self.condition_key == 'first_stage':
#     #             context = context[0]
#     #             context = F.interpolate(context, size=(64, 64), mode='bilinear', align_corners=False)
#     #             #print(context.shape)
#     #             context = context.detach()
#     #     else:
#     #         context = None
#     #     return context

#     def get_cond_stage_context(self, x_cond):
#         if self.cond_stage_model is not None:
#             context = self.cond_stage_model(x_cond)
#             if self.condition_key == 'first_stage':
#                 context = context.detach()
#         else:
#             context = None
#         return context

#     @torch.no_grad()
#     def encode(self, x, cond=True, normalize=None):
#         normalize = self.model_config.normalize_latent if normalize is None else normalize
#         #print(x.min(), x.max(), x.mean())
#         model = self.vqgan
#         x_latent = model.encoder(x)
#         if not self.model_config.latent_before_quant_conv:
#             x_latent = model.quant_conv(x_latent)
#         if normalize:
#             if cond:
#                 x_latent = (x_latent - self.cond_latent_mean) / self.cond_latent_std
#             else:
#                 x_latent = (x_latent - self.ori_latent_mean) / self.ori_latent_std
#         #print(f"📊 Encoded latent: {x_latent.shape}, min={x_latent.min().item():.3f}, max={x_latent.max().item():.3f}, std={x_latent.std().item():.4f}")
#         return x_latent

#     #@torch.no_grad()
#     def decode(self, x_latent, cond=True, normalize=None):
#         normalize = self.model_config.normalize_latent if normalize is None else normalize
#         if normalize:
#             if cond:
#                 x_latent = x_latent * self.cond_latent_std + self.cond_latent_mean
#             else:
#                 x_latent = x_latent * self.ori_latent_std + self.ori_latent_mean
#         model = self.vqgan
#         if self.model_config.latent_before_quant_conv:
#             x_latent = model.quant_conv(x_latent)
#         x_latent_quant, loss, _ = model.quantize(x_latent)
#         out = model.decode(x_latent_quant)
#         #print(out.min(), out.max(), out.mean())
#         return out

#     @torch.no_grad()
#     def sample(self, x_cond, clip_denoised=False, sample_mid_step=False):
#         x_cond_latent = self.encode(x_cond, cond=True)
#         # if self.condition_key == 'SpatialRescaler':
#         #     x_cond_latent = self.get_cond_stage_context(x_cond)
#         # else:
#         #     x_cond_latent = self.encode(x_cond, cond=True)
#         if sample_mid_step:
#             temp, one_step_temp = self.p_sample_loop(y=x_cond_latent,
#                                                      context=self.get_cond_stage_context(x_cond),
#                                                      #context = x_cond_latent,
#                                                      clip_denoised=clip_denoised,
#                                                      sample_mid_step=sample_mid_step)
#             out_samples = []
#             for i in tqdm(range(len(temp)), initial=0, desc="save output sample mid steps", dynamic_ncols=True,
#                           smoothing=0.01):
#                 with torch.no_grad():
#                     out = self.decode(temp[i].detach(), cond=False)
#                 out_samples.append(out.to('cpu'))

#             one_step_samples = []
#             for i in tqdm(range(len(one_step_temp)), initial=0, desc="save one step sample mid steps",
#                           dynamic_ncols=True,
#                           smoothing=0.01):
#                 with torch.no_grad():
#                     out = self.decode(one_step_temp[i].detach(), cond=False)
#                 one_step_samples.append(out.to('cpu'))
#             return out_samples, one_step_samples
#         else:
#             temp = self.p_sample_loop(y=x_cond_latent,
#                                       context=self.get_cond_stage_context(x_cond),
#                                       #context=x_cond_latent,
#                                       clip_denoised=clip_denoised,
#                                       sample_mid_step=sample_mid_step)
#             x_latent = temp
#             out = self.decode(x_latent, cond=False)
#             return out

#     @torch.no_grad()
#     def sample_vqgan(self, x):
#         x_rec, _ = self.vqgan(x)
#         return x_rec

#---- USED CORRECTED CODE IS ABOVE -----

# import itertools
# import pdb
# import random
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from tqdm.autonotebook import tqdm
# import numpy as np

# from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
# from model.BrownianBridge.base.modules.encoders.modules import SpatialRescaler
# from model.VQGAN.vqgan import VQModel


# def disabled_train(self, mode=True):
#     """Overwrite model.train with this function to make sure train/eval mode
#     does not change anymore."""
#     return self


# class LatentBrownianBridgeModel(BrownianBridgeModel):
#     def __init__(self, model_config):
#         super().__init__(model_config)

#         print("VQGAN Configuration:")
#         print("=" * 50)
#         vqgan_params = vars(model_config.VQGAN.params)
#         for key, value in vqgan_params.items():
#             print(f"{key}: {value}")
#         print("=" * 50)

#         self.vqgan = VQModel(**vars(model_config.VQGAN.params)).eval()
#         self.vqgan.train = disabled_train
#         for param in self.vqgan.parameters():
#             param.requires_grad = False
#         print(f"load vqgan from {model_config.VQGAN.params.ckpt_path}")

#         self.vqgan1 = VQModel(**vars(model_config.VQGAN.params)).eval()
#         self.vqgan1.train = disabled_train
#         for param in self.vqgan1.parameters():
#             param.requires_grad = False

#         # Pixel loss weight (always enabled)
#         self.pixel_loss_weight = 0.1

#         # Condition Stage Model
#         if self.condition_key == 'nocond':
#             self.cond_stage_model = None
#         elif self.condition_key == 'first_stage':
#             self.cond_stage_model = self.vqgan1
#         elif self.condition_key == 'SpatialRescaler':
#             self.cond_stage_model = SpatialRescaler(**vars(model_config.CondStageParams))
#         else:
#             raise NotImplementedError
    
#     def get_ema_net(self):
#         return self

#     def get_parameters(self):
#         if self.condition_key == 'SpatialRescaler':
#             print("get parameters to optimize: SpatialRescaler, UNet")
#             params = itertools.chain(self.denoise_fn.parameters(), self.cond_stage_model.parameters())
#         else:
#             print("get parameters to optimize: UNet")
#             params = self.denoise_fn.parameters()
#         return params

#     def apply(self, weights_init):
#         super().apply(weights_init)
#         if self.cond_stage_model is not None:
#             self.cond_stage_model.apply(weights_init)
#         return self

#     def forward(self, x, x_cond, context=None):
#         with torch.no_grad():
#             x_latent = self.encode(x, cond=False)
#             x_cond_latent = self.encode(x_cond, cond=True)
        
#         context = x_cond_latent
        
#         # Call the parent's p_losses method directly with pixel loss integration
#         return self.p_losses_with_pixel(x_latent.detach(), x_cond_latent.detach(), context, x, x_cond)

#     def p_losses_with_pixel(self, x0_latent, y_latent, context, x0_pixel, y_pixel):
#         """
#         Enhanced loss function that combines latent space loss with pixel space loss
#         """
#         b, c, h, w = x0_latent.shape
#         device = x0_latent.device
        
#         # Sample random timestep
#         t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        
#         # Generate noise
#         noise = torch.randn_like(x0_latent)
        
#         # Forward diffusion in latent space
#         x_t, objective = self.q_sample(x0_latent, y_latent, t, noise)
        
#         # Model prediction in latent space
#         objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)
        
#         # Latent space loss (original loss)
#         if self.loss_type == 'l1':
#             latent_loss = (objective - objective_recon).abs().mean()
#         elif self.loss_type == 'l2':
#             latent_loss = F.mse_loss(objective, objective_recon)
#         else:
#             raise NotImplementedError()

#         print(f'Latent Loss: {latent_loss}')
        
#         # Reconstruct x0 in latent space
#         x0_latent_recon = self.predict_x0_from_objective(x_t, y_latent, t, objective_recon)
        
#         # Decode reconstructed latent to pixel space
#         with torch.no_grad():
#             x0_pixel_recon = self.decode(x0_latent_recon, cond=False)
        
#         # Calculate pixel space loss
#         if self.loss_type == 'l1':
#             pixel_loss = (x0_pixel - x0_pixel_recon).abs().mean()
#         elif self.loss_type == 'l2':
#             pixel_loss = F.mse_loss(x0_pixel_recon, x0_pixel)
#         else:
#             raise NotImplementedError()  
        
#         print(f'Pixel Loss: {pixel_loss}')
        
#         # Combine losses
#         total_loss = latent_loss + pixel_loss #self.pixel_loss_weight * pixel_loss
        
#         # Prepare log dictionary
#         log_dict = {
#             "loss": total_loss,
#             "x0_recon": x0_latent_recon,
#             "latent_loss": latent_loss.item(),
#             "pixel_loss": pixel_loss.item()
#         }
        
#         return total_loss, log_dict

#     def get_cond_stage_context(self, x_cond):
#         if self.cond_stage_model is not None:
#             context = self.cond_stage_model(x_cond)
#             if self.condition_key == 'first_stage':
#                 context = context.detach()
#         else:
#             context = None
#         return context

#     @torch.no_grad()
#     def encode(self, x, cond=True, normalize=None):
#         normalize = self.model_config.normalize_latent if normalize is None else normalize
#         model = self.vqgan
#         x_latent = model.encoder(x)
#         if not self.model_config.latent_before_quant_conv:
#             x_latent = model.quant_conv(x_latent)
#         if normalize:
#             if cond:
#                 x_latent = (x_latent - self.cond_latent_mean) / self.cond_latent_std
#             else:
#                 x_latent = (x_latent - self.ori_latent_mean) / self.ori_latent_std
#         return x_latent

#     @torch.no_grad()
#     def decode(self, x_latent, cond=True, normalize=None):
#         normalize = self.model_config.normalize_latent if normalize is None else normalize
#         if normalize:
#             if cond:
#                 x_latent = x_latent * self.cond_latent_std + self.cond_latent_mean
#             else:
#                 x_latent = x_latent * self.ori_latent_std + self.ori_latent_mean
#         model = self.vqgan
#         if self.model_config.latent_before_quant_conv:
#             x_latent = model.quant_conv(x_latent)
#         x_latent_quant, loss, _ = model.quantize(x_latent)
#         out = model.decode(x_latent_quant)
#         return out

#     @torch.no_grad()
#     def sample(self, x_cond, clip_denoised=False, sample_mid_step=False):
#         x_cond_latent = self.encode(x_cond, cond=True)
#         if sample_mid_step:
#             temp, one_step_temp = self.p_sample_loop(y=x_cond_latent,
#                                                      context=x_cond_latent,
#                                                      clip_denoised=clip_denoised,
#                                                      sample_mid_step=sample_mid_step)
#             out_samples = []
#             for i in tqdm(range(len(temp)), initial=0, desc="save output sample mid steps", dynamic_ncols=True,
#                           smoothing=0.01):
#                 with torch.no_grad():
#                     out = self.decode(temp[i].detach(), cond=False)
#                 out_samples.append(out.to('cpu'))

#             one_step_samples = []
#             for i in tqdm(range(len(one_step_temp)), initial=0, desc="save one step sample mid steps",
#                           dynamic_ncols=True,
#                           smoothing=0.01):
#                 with torch.no_grad():
#                     out = self.decode(one_step_temp[i].detach(), cond=False)
#                 one_step_samples.append(out.to('cpu'))
#             return out_samples, one_step_samples
#         else:
#             temp = self.p_sample_loop(y=x_cond_latent,
#                                       context=x_cond_latent,
#                                       clip_denoised=clip_denoised,
#                                       sample_mid_step=sample_mid_step)
#             x_latent = temp
#             out = self.decode(x_latent, cond=False)
#             return out

#     @torch.no_grad()
#     def sample_vqgan(self, x):
#         x_rec, _ = self.vqgan(x)
#         return x_rec

    # @torch.no_grad()
    # def reverse_sample(self, x, skip=False):
    #     x_ori_latent = self.vqgan.encoder(x)
    #     temp, _ = self.brownianbridge.reverse_p_sample_loop(x_ori_latent, x, skip=skip, clip_denoised=False)
    #     x_latent = temp[-1]
    #     x_latent = self.vqgan.quant_conv(x_latent)
    #     x_latent_quant, _, _ = self.vqgan.quantize(x_latent)
    #     out = self.vqgan.decode(x_latent_quant)
    #     return out

# import itertools
# import torch
# from tqdm.autonotebook import tqdm

# from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
# from model.BrownianBridge.base.modules.encoders.modules import SpatialRescaler
# from model.VQGAN.vqgan import VQModel

# def disabled_train(self, mode=True):
#     """Overwrite model.train with this function to make sure train/eval mode
#     does not change anymore."""
#     return self

# class LatentBrownianBridgeModel(BrownianBridgeModel):
#     def __init__(self, model_config):
#         super().__init__(model_config)

#         self.vqgan = VQModel(**vars(model_config.VQGAN.params)).eval()
#         self.vqgan.train = disabled_train
#         for param in self.vqgan.parameters():
#             param.requires_grad = False
#         print(f"load vqgan from {model_config.VQGAN.params.ckpt_path}")

#         # Condition Stage Model
#         if self.condition_key == 'nocond':
#             self.cond_stage_model = None
#         elif self.condition_key == 'first_stage':
#             self.cond_stage_model = self.vqgan
#         elif self.condition_key == 'SpatialRescaler':
#             self.cond_stage_model = SpatialRescaler(**vars(model_config.CondStageParams))
#         else:
#             raise NotImplementedError

#     def get_ema_net(self):
#         return self

#     def get_parameters(self):
#         if self.condition_key == 'SpatialRescaler':
#             print("get parameters to optimize: SpatialRescaler, UNet")
#             params = itertools.chain(self.denoise_fn.parameters(), self.cond_stage_model.parameters())
#         else:
#             print("get parameters to optimize: UNet")
#             params = self.denoise_fn.parameters()
#         return params

#     def apply(self, weights_init):
#         super().apply(weights_init)
#         if self.cond_stage_model is not None:
#             self.cond_stage_model.apply(weights_init)
#         return self

#     def forward(self, x, x_cond, context=None):
#         with torch.no_grad():
#             x_latent = self.encode(x, cond=False)
#             x_cond_latent = self.encode(x_cond, cond=True)
#         context = self.get_cond_stage_context(x_cond)
#         return super().forward(x_latent.detach(), x_cond_latent.detach(), context)

#     def get_cond_stage_context(self, x_cond):
#         if self.cond_stage_model is not None:
#             context = self.cond_stage_model(x_cond)
#             if self.condition_key == 'first_stage':
#                 context = context.detach()
#         else:
#             context = None
#         return context

#     @torch.no_grad()
#     def encode(self, x, cond=True, normalize=None):
#         normalize = self.model_config.normalize_latent if normalize is None else normalize
#         model = self.vqgan
#         x_latent = model.encoder(x)
#         if not self.model_config.latent_before_quant_conv:
#             x_latent = model.quant_conv(x_latent)
#         if normalize:
#             if cond:
#                 x_latent = (x_latent - self.cond_latent_mean) / self.cond_latent_std
#             else:
#                 x_latent = (x_latent - self.ori_latent_mean) / self.ori_latent_std
#         return x_latent

#     @torch.no_grad()
#     def decode(self, x_latent, cond=True, normalize=None):
#         normalize = self.model_config.normalize_latent if normalize is None else normalize
#         if normalize:
#             if cond:
#                 x_latent = x_latent * self.cond_latent_std + self.cond_latent_mean
#             else:
#                 x_latent = x_latent * self.ori_latent_std + self.ori_latent_mean
#         model = self.vqgan
#         if self.model_config.latent_before_quant_conv:
#             x_latent = model.quant_conv(x_latent)
#         x_latent_quant, loss, _ = model.quantize(x_latent)
#         out = model.decode(x_latent_quant)
#         return out

#     @torch.no_grad()
#     def sample(self, x_cond, clip_denoised=False, sample_mid_step=False):
#         x_cond_latent = self.encode(x_cond, cond=True)
#         if sample_mid_step:
#             temp, one_step_temp = self.p_sample_loop(y=x_cond_latent,
#                                                      context=self.get_cond_stage_context(x_cond),
#                                                      clip_denoised=clip_denoised,
#                                                      sample_mid_step=sample_mid_step)
#             out_samples = []
#             for i in tqdm(range(len(temp)), initial=0, desc="save output sample mid steps", dynamic_ncols=True,
#                           smoothing=0.01):
#                 with torch.no_grad():
#                     out = self.decode(temp[i].detach(), cond=False)
#                 out_samples.append(out.to('cpu'))

#             one_step_samples = []
#             for i in tqdm(range(len(one_step_temp)), initial=0, desc="save one step sample mid steps",
#                           dynamic_ncols=True,
#                           smoothing=0.01):
#                 with torch.no_grad():
#                     out = self.decode(one_step_temp[i].detach(), cond=False)
#                 one_step_samples.append(out.to('cpu'))
#             return out_samples, one_step_samples
#         else:
#             temp = self.p_sample_loop(y=x_cond_latent,
#                                       context=self.get_cond_stage_context(x_cond),
#                                       clip_denoised=clip_denoised,
#                                       sample_mid_step=sample_mid_step)
#             x_latent = temp
#             out = self.decode(x_latent, cond=False)
#             return out

#     @torch.no_grad()
#     def sample_vqgan(self, x):
#         x_rec, _ = self.vqgan(x)
#         return x_rec

# import itertools
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from tqdm.autonotebook import tqdm
# import numpy as np

# from model.BrownianBridge.BrownianBridgeModelDual import BrownianBridgeModelDual
# from model.BrownianBridge.base.modules.encoders.modules import SpatialRescaler
# from model.VQGAN.vqgan import VQModel


# def disabled_train(self, mode=True):
#     """Overwrite model.train with this function to make sure train/eval mode
#     does not change anymore."""
#     return self


# class LatentBrownianBridgeModel(BrownianBridgeModelDual):
#     def __init__(self, model_config):
#         super().__init__(model_config)

#         print("VQGAN Configuration:")
#         print("=" * 50)
#         vqgan_params = vars(model_config.VQGAN.params)
#         for key, value in vqgan_params.items():
#             print(f"{key}: {value}")
#         print("=" * 50)

#         # Load VQGAN models
#         self.vqgan = VQModel(**vars(model_config.VQGAN.params)).eval()
#         self.vqgan.train = disabled_train
#         for param in self.vqgan.parameters():
#             param.requires_grad = False
#         print(f"load vqgan from {model_config.VQGAN.params.ckpt_path}")

#         self.vqgan1 = VQModel(**vars(model_config.VQGAN.params)).eval()
#         self.vqgan1.train = disabled_train
#         for param in self.vqgan1.parameters():
#             param.requires_grad = False

#         # Condition Stage Model
#         if self.condition_key == 'nocond':
#             self.cond_stage_model = None
#         elif self.condition_key == 'first_stage':
#             self.cond_stage_model = self.vqgan1
#         elif self.condition_key == 'SpatialRescaler':
#             self.cond_stage_model = SpatialRescaler(**vars(model_config.CondStageParams))
#         else:
#             raise NotImplementedError
    
#     def get_ema_net(self):
#         return self

#     def get_parameters(self):
#         """Return parameters for both networks"""
#         if self.condition_key == 'SpatialRescaler':
#             print("get parameters to optimize: SpatialRescaler, Forward UNet, Reverse UNet")
#             params = itertools.chain(
#                 self.denoise_fn.parameters(), 
#                 self.noise_fn.parameters(),
#                 self.cond_stage_model.parameters()
#             )
#         else:
#             print("get parameters to optimize: Forward UNet, Reverse UNet")
#             params = itertools.chain(self.denoise_fn.parameters(), self.noise_fn.parameters())
#         return params

#     def apply(self, weights_init):
#         super().apply(weights_init)
#         if self.cond_stage_model is not None:
#             self.cond_stage_model.apply(weights_init)
#         return self

#     def forward(self, x, x_cond, context=None):
#         """Original forward method for simultaneous training"""
#         with torch.no_grad():
#             x_latent = self.encode(x, cond=False)
#             x_cond_latent = self.encode(x_cond, cond=True)
        
#         context = x_cond_latent
#         return super().forward(x_latent.detach(), x_cond_latent.detach(), context)

#     def train_forward_only(self, x, x_cond, context=None):
#         """Train only forward network in latent space"""
#         with torch.no_grad():
#             x_latent = self.encode(x, cond=False)
#             x_cond_latent = self.encode(x_cond, cond=True)
        
#         context = x_cond_latent
#         return super().train_forward_only(x_latent.detach(), x_cond_latent.detach(), context)

#     def train_reverse_only(self, x, x_cond, context=None):
#         """Train only reverse network in latent space"""
#         with torch.no_grad():
#             x_latent = self.encode(x, cond=False)
#             x_cond_latent = self.encode(x_cond, cond=True)
        
#         context = x_cond_latent
#         return super().train_reverse_only(x_latent.detach(), x_cond_latent.detach(), context)

#     def get_cond_stage_context(self, x_cond):
#         if self.cond_stage_model is not None:
#             context = self.cond_stage_model(x_cond)
#             if self.condition_key == 'first_stage':
#                 context = context.detach()
#         else:
#             context = None
#         return context

#     @torch.no_grad()
#     def encode(self, x, cond=True, normalize=None):
#         normalize = self.model_config.normalize_latent if normalize is None else normalize
#         model = self.vqgan
#         x_latent = model.encoder(x)
#         if not self.model_config.latent_before_quant_conv:
#             x_latent = model.quant_conv(x_latent)
#         if normalize:
#             if cond:
#                 x_latent = (x_latent - self.cond_latent_mean) / self.cond_latent_std
#             else:
#                 x_latent = (x_latent - self.ori_latent_mean) / self.ori_latent_std
#         return x_latent

#     @torch.no_grad()
#     def decode(self, x_latent, cond=True, normalize=None):
#         normalize = self.model_config.normalize_latent if normalize is None else normalize
#         if normalize:
#             if cond:
#                 x_latent = x_latent * self.cond_latent_std + self.cond_latent_mean
#             else:
#                 x_latent = x_latent * self.ori_latent_std + self.ori_latent_mean
#         model = self.vqgan
#         if self.model_config.latent_before_quant_conv:
#             x_latent = model.quant_conv(x_latent)
#         x_latent_quant, loss, _ = model.quantize(x_latent)
#         out = model.decode(x_latent_quant)
#         return out

#     @torch.no_grad()
#     def sample(self, x_cond, clip_denoised=False, sample_mid_step=False):
#         x_cond_latent = self.encode(x_cond, cond=True)
        
#         if sample_mid_step:
#             # For sample_mid_step, we need to implement our own sampling loop
#             # since the parent doesn't support it
#             x_t = x_cond_latent.clone()
#             samples = [x_t]
            
#             for i in tqdm(range(len(self.steps)), desc='Sampling Mid Steps'):
#                 x_t = self.p_sample(x_t, x_cond_latent, x_cond_latent, i)
#                 if clip_denoised:
#                     x_t.clamp_(-1., 1.)
#                 samples.append(x_t.clone())
            
#             # Decode all samples
#             out_samples = []
#             for sample in samples:
#                 out = self.decode(sample.detach(), cond=False)
#                 out_samples.append(out.to('cpu'))
            
#             return out_samples, out_samples  # Return same for both outputs
#         else:
#             # Use parent's p_sample_loop for simple sampling
#             temp = self.p_sample_loop(y=x_cond_latent, context=x_cond_latent, clip_denoised=clip_denoised)
#             x_latent = temp
#             out = self.decode(x_latent, cond=False)
#             return out

#     @torch.no_grad() 
#     def p_sample_loop(self, y, context=None, clip_denoised=True):
#         """Override to match parent signature"""
#         return super().p_sample_loop(y, context, clip_denoised)

#     @torch.no_grad()
#     def sample_vqgan(self, x):
#         x_rec, _ = self.vqgan(x)
#         return x_rec

# import itertools
# import torch
# import torch.nn as nn
# from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
# from model.BrownianBridge.base.modules.encoders.modules import SpatialRescaler
# from model.VQGAN.vqgan import VQModel
# from tqdm.autonotebook import tqdm

# def disabled_train(self, mode=True):
#     return self

# class LatentBrownianBridgeModel(BrownianBridgeModel):
#     def __init__(self, model_config):
#         super().__init__(model_config)

#         print("VQGAN Configuration:")
#         print("=" * 50)
#         # 1. Load VQGAN (Used for Encoding Start & End Points)
#         self.vqgan = VQModel(**vars(model_config.VQGAN.params)).eval()
#         self.vqgan.train = disabled_train
#         for param in self.vqgan.parameters():
#             param.requires_grad = False
#         print(f"load vqgan from {model_config.VQGAN.params.ckpt_path}")

#         # 2. Duplicate VQGAN (Optional, but keeps logic clean)
#         self.vqgan1 = VQModel(**vars(model_config.VQGAN.params)).eval()
#         self.vqgan1.train = disabled_train
#         for param in self.vqgan1.parameters():
#             param.requires_grad = False

#         # 3. Setup Context Model (What guides the UNet?)
#         if self.condition_key == 'nocond':
#             self.cond_stage_model = None
#         elif self.condition_key == 'first_stage':
#             self.cond_stage_model = self.vqgan1
#         elif self.condition_key == 'SpatialRescaler':
#             self.cond_stage_model = SpatialRescaler(**vars(model_config.CondStageParams))
#         else:
#             raise NotImplementedError
    
#     def get_parameters(self):
#         if self.condition_key == 'SpatialRescaler':
#             print("Optimizing: SpatialRescaler + UNet")
#             params = itertools.chain(self.denoise_fn.parameters(), self.cond_stage_model.parameters())
#         else:
#             print("Optimizing: UNet Only")
#             params = self.denoise_fn.parameters()
#         return params

#     def forward(self, x, x_cond, context=None):
#         with torch.no_grad():
#             # 1. Encode Target (Fluorescence) -> Latent End Point
#             x_latent = self.encode(x, cond=False)
            
#             # 2. Encode Condition (Brightfield) -> Latent Start Point
#             # ALWAYS use VQGAN here to get the "Structure" of the cell
#             x_cond_latent = self.encode(x_cond, cond=True)
            
#         # 3. Get Context (What the UNet pays attention to)
#         # This handles the routing safely (VQGAN vs Rescaler)
#         context = self.get_cond_stage_context(x_cond)
        
#         return super().forward(x_latent.detach(), x_cond_latent.detach(), context)

#     def get_cond_stage_context(self, x_cond):
#         """
#         Safely extracts the context feature map.
#         """
#         if self.condition_key == 'first_stage':
#             # FIX: Use encode() for VQGAN to get the latent map, NOT the image tuple
#             return self.encode(x_cond, cond=True)
            
#         elif self.condition_key == 'SpatialRescaler':
#             # Use the Rescaler directly
#             return self.cond_stage_model(x_cond)
            
#         return None # For nocond

#     @torch.no_grad()
#     def encode(self, x, cond=True):
#         normalize = self.model_config.normalize_latent
#         model = self.vqgan
#         x_latent = model.encoder(x)
#         if not self.model_config.latent_before_quant_conv:
#             x_latent = model.quant_conv(x_latent)
        
#         if normalize:
#             if cond:
#                 x_latent = (x_latent - self.cond_latent_mean) / self.cond_latent_std
#             else:
#                 x_latent = (x_latent - self.ori_latent_mean) / self.ori_latent_std
#         return x_latent

#     @torch.no_grad()
#     def decode(self, x_latent, cond=True):
#         normalize = self.model_config.normalize_latent
#         if normalize:
#             if cond:
#                 x_latent = x_latent * self.cond_latent_std + self.cond_latent_mean
#             else:
#                 x_latent = x_latent * self.ori_latent_std + self.ori_latent_mean
        
#         model = self.vqgan
#         if self.model_config.latent_before_quant_conv:
#             x_latent = model.quant_conv(x_latent)
#         x_latent_quant, _, _ = model.quantize(x_latent)
#         return model.decode(x_latent_quant)

#     @torch.no_grad()
#     def sample(self, x_cond, clip_denoised=False, sample_mid_step=False):
#         # 1. Start Point is ALWAYS VQGAN Latent
#         x_cond_latent = self.encode(x_cond, cond=True)
        
#         # 2. Context depends on your config
#         context = self.get_cond_stage_context(x_cond)

#         if sample_mid_step:
#             temp, _ = self.p_sample_loop(y=x_cond_latent,
#                                          context=context,
#                                          clip_denoised=clip_denoised,
#                                          sample_mid_step=sample_mid_step)
#             out_samples = []
#             for i in tqdm(range(len(temp)), desc="saving mid steps"):
#                 out = self.decode(temp[i].detach(), cond=False)
#                 out_samples.append(out.cpu())
#             return out_samples, []
#         else:
#             temp = self.p_sample_loop(y=x_cond_latent,
#                                       context=context, # FIX: Use correct context here
#                                       clip_denoised=clip_denoised,
#                                       sample_mid_step=sample_mid_step)
#             out = self.decode(temp, cond=False)
#             return out

#     @torch.no_grad()
#     def sample_vqgan(self, x):
#         return self.vqgan(x)[0]

#--- add scale
# import itertools
# import torch
# import torch.nn as nn
# from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
# from model.BrownianBridge.base.modules.encoders.modules import SpatialRescaler
# from model.VQGAN.vqgan import VQModel
# from tqdm.autonotebook import tqdm

# def disabled_train(self, mode=True):
#     """Overwrite model.train with this function to make sure train/eval mode
#     does not change anymore."""
#     return self

# class LatentBrownianBridgeModel(BrownianBridgeModel):
#     def __init__(self, model_config):
#         super().__init__(model_config)
        
#         # Flag to ensure we only print stats once to avoid console spam
#         self.has_printed_stats = False 

#         print("VQGAN Configuration:")
#         print("=" * 50)
#         # 1. Load VQGAN (Used for Encoding Start & End Points)
#         self.vqgan = VQModel(**vars(model_config.VQGAN.params)).eval()
#         self.vqgan.train = disabled_train
#         for param in self.vqgan.parameters():
#             param.requires_grad = False
#         print(f"load vqgan from {model_config.VQGAN.params.ckpt_path}")

#         # 2. Duplicate VQGAN (Optional, but keeps logic clean for older configs)
#         self.vqgan1 = VQModel(**vars(model_config.VQGAN.params)).eval()
#         self.vqgan1.train = disabled_train
#         for param in self.vqgan1.parameters():
#             param.requires_grad = False

#         # 3. Setup Context Model (What guides the UNet?)
#         if self.condition_key == 'nocond':
#             self.cond_stage_model = None
#         elif self.condition_key == 'first_stage':
#             self.cond_stage_model = self.vqgan1
#         elif self.condition_key == 'SpatialRescaler':
#             self.cond_stage_model = SpatialRescaler(**vars(model_config.CondStageParams))
#         else:
#             raise NotImplementedError
    
#     def get_parameters(self):
#         if self.condition_key == 'SpatialRescaler':
#             print("Optimizing: SpatialRescaler + UNet")
#             params = itertools.chain(self.denoise_fn.parameters(), self.cond_stage_model.parameters())
#         else:
#             print("Optimizing: UNet Only")
#             params = self.denoise_fn.parameters()
#         return params

#     def forward(self, x, x_cond, context=None):
#         with torch.no_grad():
#             # 1. Encode Target (Fluorescence) -> Latent End Point
#             x_latent = self.encode(x, cond=False)
            
#             # 2. Encode Condition (Brightfield) -> Latent Start Point
#             # ALWAYS use VQGAN here to get the "Structure" of the cell
#             x_cond_latent = self.encode(x_cond, cond=True)
            
#         # 3. Get Context (What the UNet pays attention to)
#         # This handles the routing safely (VQGAN vs Rescaler)
#         context = self.get_cond_stage_context(x_cond)
        
#         return super().forward(x_latent.detach(), x_cond_latent.detach(), context)

#     def get_cond_stage_context(self, x_cond):
#         """
#         Safely extracts the context feature map.
#         """
#         if self.condition_key == 'first_stage':
#             # FIX: Use encode() for VQGAN to get the latent map, NOT the image tuple
#             return self.encode(x_cond, cond=True)
            
#         elif self.condition_key == 'SpatialRescaler':
#             # Use the Rescaler directly
#             return self.cond_stage_model(x_cond)
            
#         return None # For nocond

#     @torch.no_grad()
#     def encode(self, x, cond=True):
#         normalize = self.model_config.normalize_latent
#         model = self.vqgan
#         x_latent = model.encoder(x)
#         if not self.model_config.latent_before_quant_conv:
#             x_latent = model.quant_conv(x_latent)

#         # --- LATENT SCALE CHECK (Runs Once) ---
#         if not self.has_printed_stats and cond:
#             print("\n" + "="*50)
#             print("🔎 CHECKING VQGAN LATENT SCALE (First Batch Only)")
#             print(f"   Shape: {x_latent.shape}")
#             print(f"   Mean:  {x_latent.mean().item():.4f}")
#             print(f"   Std:   {x_latent.std().item():.4f}")
#             if x_latent.std().item() < 0.5:
#                 print("   ⚠️ WARNING: Std < 0.5. 'normalize_latent: True' is HIGHLY RECOMMENDED.")
#             print(f"   Min:   {x_latent.min().item():.4f}")
#             print(f"   Max:   {x_latent.max().item():.4f}")
#             print(f"   Normalizing Active? {normalize}")
#             print("="*50 + "\n")
#             self.has_printed_stats = True
#         # ----------------------------------
        
#         if normalize:
#             if cond:
#                 x_latent = (x_latent - self.cond_latent_mean) / self.cond_latent_std
#             else:
#                 x_latent = (x_latent - self.ori_latent_mean) / self.ori_latent_std
#         return x_latent

#     @torch.no_grad()
#     def decode(self, x_latent, cond=True):
#         normalize = self.model_config.normalize_latent
#         if normalize:
#             if cond:
#                 x_latent = x_latent * self.cond_latent_std + self.cond_latent_mean
#             else:
#                 x_latent = x_latent * self.ori_latent_std + self.ori_latent_mean
        
#         model = self.vqgan
#         if self.model_config.latent_before_quant_conv:
#             x_latent = model.quant_conv(x_latent)
#         x_latent_quant, _, _ = model.quantize(x_latent)
#         return model.decode(x_latent_quant)

#     @torch.no_grad()
#     def sample(self, x_cond, clip_denoised=False, sample_mid_step=False):
#         # 1. Start Point is ALWAYS VQGAN Latent
#         x_cond_latent = self.encode(x_cond, cond=True)
        
#         # 2. Context depends on your config
#         context = self.get_cond_stage_context(x_cond)

#         if sample_mid_step:
#             temp, _ = self.p_sample_loop(y=x_cond_latent,
#                                          context=context,
#                                          clip_denoised=clip_denoised,
#                                          sample_mid_step=sample_mid_step)
#             out_samples = []
#             for i in tqdm(range(len(temp)), desc="saving mid steps"):
#                 out = self.decode(temp[i].detach(), cond=False)
#                 out_samples.append(out.cpu())
#             return out_samples, []
#         else:
#             temp = self.p_sample_loop(y=x_cond_latent,
#                                       context=context, # FIX: Use correct context here
#                                       clip_denoised=clip_denoised,
#                                       sample_mid_step=sample_mid_step)
#             out = self.decode(temp, cond=False)
#             return out

#     @torch.no_grad()
#     def sample_vqgan(self, x):
#         return self.vqgan(x)[0]

import itertools
import torch
import torch.nn as nn
from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
from model.BrownianBridge.base.modules.encoders.modules import SpatialRescaler
from model.VQGAN.vqgan import VQModel
from tqdm.autonotebook import tqdm

def disabled_train(self, mode=True):
    """Overwrite model.train with this function to make sure train/eval mode
    does not change anymore."""
    return self

class LatentBrownianBridgeModel(BrownianBridgeModel):
    def __init__(self, model_config):
        super().__init__(model_config)
        
        # Flag to ensure we only print stats once to avoid console spam
        self.has_printed_stats = False 

        print("VQGAN Configuration:")
        print("=" * 50)
        # 1. Load VQGAN (Used for Encoding Start & End Points)
        self.vqgan = VQModel(**vars(model_config.VQGAN.params)).eval()
        self.vqgan.train = disabled_train
        for param in self.vqgan.parameters():
            param.requires_grad = False
        print(f"load vqgan from {model_config.VQGAN.params.ckpt_path}")

        # 2. Duplicate VQGAN (Optional, but keeps logic clean for older configs)
        self.vqgan1 = VQModel(**vars(model_config.VQGAN.params)).eval()
        self.vqgan1.train = disabled_train
        for param in self.vqgan1.parameters():
            param.requires_grad = False

        # 3. Setup Context Model (What guides the UNet?)
        if self.condition_key == 'nocond':
            self.cond_stage_model = None
        elif self.condition_key == 'first_stage':
            self.cond_stage_model = self.vqgan1
        elif self.condition_key == 'SpatialRescaler':
            self.cond_stage_model = SpatialRescaler(**vars(model_config.CondStageParams))
        else:
            raise NotImplementedError
    
    def get_parameters(self):
        if self.condition_key == 'SpatialRescaler':
            print("Optimizing: SpatialRescaler + UNet")
            params = itertools.chain(self.denoise_fn.parameters(), self.cond_stage_model.parameters())
        else:
            print("Optimizing: UNet Only")
            params = self.denoise_fn.parameters()
        return params

    def forward(self, x, x_cond, context=None):
        with torch.no_grad():
            # 1. Encode Target (Fluorescence) -> Latent End Point
            x_latent = self.encode(x, cond=False)
            
            # 2. Encode Condition (Brightfield) -> Latent Start Point
            # ALWAYS use VQGAN here to get the "Structure" of the cell
            x_cond_latent = self.encode(x_cond, cond=True)
            
        # 3. Context: the brightfield latent z_T, concatenated with x_t at the U-Net input.
        # The released checkpoint was trained this way; the SpatialRescaler output is not used.
        context = x_cond_latent
        
        return super().forward(x_latent.detach(), x_cond_latent.detach(), context)

    def get_cond_stage_context(self, x_cond):
        """
        Safely extracts the context feature map.
        """
        if self.condition_key == 'first_stage':
            # FIX: Use encode() for VQGAN to get the latent map, NOT the image tuple
            return self.encode(x_cond, cond=True)
            
        elif self.condition_key == 'SpatialRescaler':
            # Use the Rescaler directly
            return self.cond_stage_model(x_cond)
            
        return None # For nocond

    @torch.no_grad()
    def encode(self, x, cond=True, normalize=None):
        normalize = self.model_config.normalize_latent if normalize is None else normalize
        #normalize = self.model_config.normalize_latent
        model = self.vqgan
        x_latent = model.encoder(x)
        if not self.model_config.latent_before_quant_conv:
            x_latent = model.quant_conv(x_latent)

        # --- LATENT SCALE CHECK (Runs Once) ---
        if not self.has_printed_stats and cond:
            print("\n" + "="*50)
            print("🔎 CHECKING VQGAN LATENT SCALE (First Batch Only)")
            print(f"   Shape: {x_latent.shape}")
            print(f"   Mean:  {x_latent.mean().item():.4f}")
            print(f"   Std:   {x_latent.std().item():.4f}")
            if x_latent.std().item() < 0.5:
                print("   ⚠️ WARNING: Std < 0.5. 'normalize_latent: True' is HIGHLY RECOMMENDED.")
            print(f"   Min:   {x_latent.min().item():.4f}")
            print(f"   Max:   {x_latent.max().item():.4f}")
            print(f"   Normalizing Active? {normalize}")
            print("="*50 + "\n")
            self.has_printed_stats = True
        # ----------------------------------
        
        if normalize:
            if cond:
                x_latent = (x_latent - self.cond_latent_mean) / self.cond_latent_std
            else:
                x_latent = (x_latent - self.ori_latent_mean) / self.ori_latent_std
        return x_latent

    @torch.no_grad()
    def decode(self, x_latent, cond=True, normalize=None):
        normalize = self.model_config.normalize_latent if normalize is None else normalize
        if normalize:
            if cond:
                x_latent = x_latent * self.cond_latent_std + self.cond_latent_mean
            else:
                x_latent = x_latent * self.ori_latent_std + self.ori_latent_mean
        
        model = self.vqgan
        if self.model_config.latent_before_quant_conv:
            x_latent = model.quant_conv(x_latent)
        x_latent_quant, _, _ = model.quantize(x_latent)
        return model.decode(x_latent_quant)

    @torch.no_grad()
    def sample(self, x_cond, clip_denoised=False, sample_mid_step=False):
        # 1. Start Point is ALWAYS VQGAN Latent
        x_cond_latent = self.encode(x_cond, cond=True)
        
        # 2. Context: the brightfield latent z_T, as in training (see forward)
        context = x_cond_latent

        if sample_mid_step:
            temp, _ = self.p_sample_loop(y=x_cond_latent,
                                         context=context,
                                         clip_denoised=clip_denoised,
                                         sample_mid_step=sample_mid_step)
            out_samples = []
            for i in tqdm(range(len(temp)), desc="saving mid steps"):
                out = self.decode(temp[i].detach(), cond=False)
                out_samples.append(out.cpu())
            return out_samples, []
        else:
            temp = self.p_sample_loop(y=x_cond_latent,
                                      context=context, # FIX: Use correct context here
                                      clip_denoised=clip_denoised,
                                      sample_mid_step=sample_mid_step)
            out = self.decode(temp, cond=False)
            return out

    @torch.no_grad()
    def sample_vqgan(self, x):
        return self.vqgan(x)[0]