# from torch.utils.data import Dataset
# import torchvision.transforms as transforms
# from PIL import Image
# from pathlib import Path


# class ImagePathDataset(Dataset):
#     def __init__(self, image_paths, image_size=(256, 256), flip=False, to_normal=False):
#         self.image_size = image_size
#         self.image_paths = image_paths
#         self._length = len(image_paths)
#         self.flip = flip
#         self.to_normal = to_normal # 是否归一化到[-1, 1]

#     def __len__(self):
#         if self.flip:
#             return self._length * 2
#         return self._length

#     def __getitem__(self, index):
#         p = 0.0
#         if index >= self._length:
#             index = index - self._length
#             p = 1.0

#         transform = transforms.Compose([
#             transforms.RandomHorizontalFlip(p=p),
#             transforms.Resize(self.image_size),
#             transforms.ToTensor()
#         ])

#         img_path = self.image_paths[index]
#         image = None
#         try:
#             image = Image.open(img_path)
#         except BaseException as e:
#             print(img_path)

#         if not image.mode == 'RGB':
#             image = image.convert('RGB')

#         image = transform(image)

#         if self.to_normal:
#             image = (image - 0.5) * 2.
#             image.clamp_(-1., 1.)
        
#         image_name = Path(img_path).stem
#         return image, image_name

from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image
from pathlib import Path
import random

class ImagePathDataset(Dataset):
    def __init__(self, image_paths, image_size=(256, 256), flip=False, rotate=False, to_normal=False, shared_rotation_angles=None):
        self.image_size = image_size
        self.image_paths = image_paths
        self._length = len(image_paths)
        self.flip = flip
        self.rotate = rotate
        self.to_normal = to_normal  # 是否归一化到[-1, 1]
        
        # Use shared rotation angles if provided, otherwise generate new ones
        if self.rotate:
            if shared_rotation_angles is not None:
                self.rotation_angles = shared_rotation_angles
            else:
                random.seed(42)  # For reproducible results
                self.rotation_angles = [random.choice([90, 180, 270]) for _ in range(self._length)]
        
    def __len__(self):
        if self.flip and self.rotate:
            return self._length * 3  # original, flip, rotate
        elif self.flip:
            return self._length * 2  # original, flip
        elif self.rotate:
            return self._length * 2  # original, rotate
        return self._length
    
    def __getitem__(self, index):
        # Determine which variant we're accessing
        original_index = index % self._length
        variant = index // self._length
        
        # Default values
        flip_p = 0.0
        rotation_angle = 0
        
        if self.flip and self.rotate:
            # 3 variants: [original, flip, rotate]
            if variant == 1:  # flip
                flip_p = 1.0
            elif variant == 2:  # rotate
                rotation_angle = self.rotation_angles[original_index]
        elif self.flip and not self.rotate:
            # 2 variants: [original, flip]
            if variant == 1:
                flip_p = 1.0
        elif not self.flip and self.rotate:
            # 2 variants: [original, rotate]
            if variant == 1:
                rotation_angle = self.rotation_angles[original_index]
        
        # Load image
        img_path = self.image_paths[original_index]
        image = None
        try:
            image = Image.open(img_path)
        except BaseException as e:
            print(img_path)
            
        if not image.mode == 'RGB':
            image = image.convert('RGB')
        
        # Apply transformations
        image = transforms.Compose([
            transforms.RandomHorizontalFlip(p=flip_p),
            transforms.Resize(self.image_size),
        ])(image)
        
        # Apply rotation if needed
        if rotation_angle > 0:
            image = transforms.functional.rotate(image, rotation_angle)
        
        # Convert to tensor
        image = transforms.ToTensor()(image)
        
        # Normalize if requested
        if self.to_normal:
            image = (image - 0.5) * 2.
            image.clamp_(-1., 1.)
        
        image_name = Path(img_path).stem
        return image, image_name