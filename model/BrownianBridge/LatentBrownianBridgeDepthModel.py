import itertools
import pdb
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.autonotebook import tqdm
import numpy as np
import os

from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
from model.BrownianBridge.base.modules.encoders.modules import SpatialRescaler
from model.VQGAN.vqgan import VQModel


def disabled_train(self, mode=True):
    """Overwrite model.train with this function to make sure train/eval mode
    does not change anymore."""
    return self


class LatentBrownianBridgeDepthModel(BrownianBridgeModel):
    def __init__(self, model_config):
        super().__init__(model_config)

        # Depth map paths (same as CPDM attention maps)
        self.depth_map_train_path = model_config.depth_map_train_path
        self.depth_map_val_path = model_config.depth_map_val_path

        self.vqgan = VQModel(**vars(model_config.VQGAN.params)).eval()
        self.vqgan.train = disabled_train
        for param in self.vqgan.parameters():
            param.requires_grad = False
        print(f"load vqgan from {model_config.VQGAN.params.ckpt_path}")

        self.vqgan1 = VQModel(**vars(model_config.VQGAN.params)).eval()
        self.vqgan1.train = disabled_train
        for param in self.vqgan1.parameters():
            param.requires_grad = False

        # Condition Stage Model
        if self.condition_key == 'nocond':
            self.cond_stage_model = None
            self.cond_stage_model1 = None
        elif self.condition_key == 'first_stage':
            self.cond_stage_model = self.vqgan1
            self.cond_stage_model1 = self.vqgan1  # For depth maps
        elif self.condition_key == 'SpatialRescaler':
            self.cond_stage_model = SpatialRescaler(**vars(model_config.CondStageParams))  # for rescale the BF
            self.cond_stage_model1 = SpatialRescaler(**vars(model_config.CondStageParams1))  # for rescale the DM
        else:
            raise NotImplementedError
    
    def get_ema_net(self):
        return self

    def get_parameters(self):
        if self.condition_key == 'SpatialRescaler':
            print("get parameters to optimize: SpatialRescaler (BF), SpatialRescaler (DM), UNet")
            params = itertools.chain(self.denoise_fn.parameters(), 
                                     self.cond_stage_model.parameters(),
                                     self.cond_stage_model1.parameters())
        else:
            print("get parameters to optimize: UNet")
            params = self.denoise_fn.parameters()
        return params

    def apply(self, weights_init):
        super().apply(weights_init)
        if self.cond_stage_model is not None:
            self.cond_stage_model.apply(weights_init)
        if self.cond_stage_model1 is not None:
            self.cond_stage_model1.apply(weights_init)
        return self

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

        # This should now match perfectly
        assert depth_batch.shape[0] == expected_batch_size, f"Depth batch size {depth_batch.shape[0]} != expected {expected_batch_size}"
        
        return depth_batch

    def forward(self, x, x_name, x_cond, stage, context=None):
        """
        Forward pass with depth conditioning
        
        Args:
            x: target fluorescence images (B, 3, H, W)
            x_name: list of image names for loading depth maps
            x_cond: source brightfield images (B, 3, H, W) 
            stage: 'train' or 'val'
            context: additional context (optional)
        """
        with torch.no_grad():
            x_latent = self.encode(x, cond=False)
            x_cond_latent = self.encode(x_cond, cond=True)
        
        # Get depth maps for current batch
        depth_map = self.get_depth_map(x_name, x_cond_latent, stage)

        bf_context = self.get_cond_stage_context(x_cond)
        #print(bf_context.min(), bf_context.max())
        # Process depth through condition model
        depth_context = self.get_cond_stage_context1(depth_map)
        #print(depth_context.min(), depth_context.max())

        depth_attention = torch.sigmoid(depth_context)  # Convert to attention weights
        context = bf_context * depth_attention
        
        # Use both contexts
        #context = torch.cat([bf_context, depth_context], dim=1) if bf_context is not None and depth_context is not None else None
        
        # Ensure context is not None
        if context is None:
            print("⚠️  Warning: depth_context is None, using x_cond_latent as fallback")
            context = x_cond_latent
        
        # print(f"Context shape: {context.shape}")
        
        return super().forward(x_latent.detach(), x_cond_latent.detach(), context)

    def get_cond_stage_context(self, x_cond):
        """Process brightfield images through condition stage model"""
        if self.cond_stage_model is not None:
            context = self.cond_stage_model(x_cond)
            if self.condition_key == 'first_stage':
                context = context[0]
                context = F.interpolate(context, size=(64, 64), mode='bilinear', align_corners=False)
                context = context.detach()
            elif self.condition_key == 'SpatialRescaler':
                context = context.detach()
        else:
            context = None
        return context

    def get_cond_stage_context1(self, depth_map):
        """Process depth maps through condition stage model"""
        if self.cond_stage_model1 is not None:
            context = self.cond_stage_model1(depth_map)
            if self.condition_key == 'first_stage':
                context = context[0]
                context = F.interpolate(context, size=(64, 64), mode='bilinear', align_corners=False)
                context = context.detach()
        else:
            context = None
        return context

    @torch.no_grad()
    def encode(self, x, cond=True, normalize=None):
        normalize = self.model_config.normalize_latent if normalize is None else normalize
        model = self.vqgan
        x_latent = model.encoder(x)
        if not self.model_config.latent_before_quant_conv:
            x_latent = model.quant_conv(x_latent)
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
        x_latent_quant, loss, _ = model.quantize(x_latent)
        out = model.decode(x_latent_quant)
        return out

    @torch.no_grad()
    def sample(self, x_cond, x_name, stage, clip_denoised=False, sample_mid_step=False):
        """
        Sample with depth conditioning
        
        Args:
            x_cond: brightfield images (B, 3, H, W)
            x_name: list of image names for loading depth maps 
            stage: 'train' or 'val'
            clip_denoised: whether to clip denoised output
            sample_mid_step: whether to return intermediate steps
        """
        # print(f"🔍 sample() debug:")
        # print(f"   x_cond shape: {x_cond.shape}")
        # print(f"   x_name length: {len(x_name) if x_name else 0}")
        # print(f"   stage: {stage}")
        
        batch_size = x_cond.shape[0]
        x_cond_latent = self.encode(x_cond, cond=True)
        
        # Prepare context with depth conditioning
        if x_name is not None:
            # Get depth maps - ensure correct batch size
            depth_map = self.get_depth_map(x_name, x_cond_latent, stage)
            
            # Process depth maps
            depth_context = self.get_cond_stage_context1(depth_map)
            bf_context = self.get_cond_stage_context(x_cond)

            depth_attention = torch.sigmoid(depth_context)  # Convert to attention weights
            context = bf_context * depth_attention
            
            # Use both contexts
            #context = torch.cat([bf_context, depth_context], dim=1) if bf_context is not None and depth_context is not None else None
        else:
            # No depth conditioning, use brightfield
            context = self.get_cond_stage_context(x_cond)
            if context is None:
                context = x_cond_latent
        
        # Ensure context is not None and has correct batch size
        if context is None:
            print("⚠️  Warning: context is None, using x_cond_latent as fallback")
            context = x_cond_latent
        
        # Ensure batch size consistency
        if context.shape[0] != batch_size:
            print(f"⚠️  Context batch size mismatch in sample(): {context.shape[0]} vs {batch_size}")
            #context = context[:batch_size]  # Truncate to match
        
        # print(f"✅ Final sampling context: {context.shape}")
        
        if sample_mid_step:
            temp, one_step_temp = self.p_sample_loop(y=x_cond_latent,
                                                     context=context,
                                                     clip_denoised=clip_denoised,
                                                     sample_mid_step=sample_mid_step)
            out_samples = []
            for i in tqdm(range(len(temp)), initial=0, desc="save output sample mid steps", dynamic_ncols=True,
                          smoothing=0.01):
                with torch.no_grad():
                    out = self.decode(temp[i].detach(), cond=False)
                out_samples.append(out.to('cpu'))

            one_step_samples = []
            for i in tqdm(range(len(one_step_temp)), initial=0, desc="save one step sample mid steps",
                          dynamic_ncols=True,
                          smoothing=0.01):
                with torch.no_grad():
                    out = self.decode(one_step_temp[i].detach(), cond=False)
                one_step_samples.append(out.to('cpu'))
            return out_samples, one_step_samples
        else:
            temp = self.p_sample_loop(y=x_cond_latent,
                                      context=context,
                                      clip_denoised=clip_denoised,
                                      sample_mid_step=sample_mid_step)
            x_latent = temp
            out = self.decode(x_latent, cond=False)
            return out

    @torch.no_grad()
    def sample_vqgan(self, x):
        """Sample using VQGAN reconstruction"""
        x_rec, _ = self.vqgan(x)
        return x_rec