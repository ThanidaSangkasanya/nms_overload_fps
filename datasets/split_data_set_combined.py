# import cv2
# import fnmatch
# import os
# import torch
# import torch.nn.functional as F
# from torch.utils.data import DataLoader, SubsetRandomSampler
# import numpy as np
# from torch.utils.data import Dataset
# import random


# # ── ต้องอยู่ระดับบนสุดของไฟล์ (module-level) ไม่ใช่ nested function ──
# # เพื่อให้ Windows spawn multiprocessing pickle ได้
# def seed_worker(worker_id):
#     worker_seed = torch.initial_seed() % 2**32
#     np.random.seed(worker_seed)
#     random.seed(worker_seed)


# class SplitDatasetCombined_BDD:
#     def __init__(self, img_dir, lab_dir, max_lab, img_size, transform=None, collate_fn=None,
#                  val_transform=None):
#         """
#         val_transform: transform สำหรับ val/test (เช่นแค่ resize ไม่มี random aug)
#                        ถ้าไม่ส่ง (None) จะใช้ transform เดียวกับ train เหมือนโค้ดเดิม
#         """
#         if val_transform is None:
#             val_transform = transform

#         self.dataset_train = CustomDataset(type_ds='train',
#                                            img_dir=img_dir,
#                                            lab_dir=lab_dir,
#                                            max_lab=max_lab,
#                                            img_size=img_size,
#                                            transform=transform)
#         self.dataset_val = CustomDataset(type_ds='val',
#                                          img_dir=img_dir,
#                                          lab_dir=lab_dir,
#                                          max_lab=max_lab,
#                                          img_size=img_size,
#                                          transform=val_transform)
#         self.dataset_test = CustomDataset(type_ds='test',
#                                           img_dir=img_dir,
#                                           lab_dir=lab_dir,
#                                           max_lab=max_lab,
#                                           img_size=img_size,
#                                           transform=val_transform)
#         self.img_dir = img_dir
#         self.collate_fn = collate_fn

#     def __call__(self, val_split, shuffle_dataset, random_seed, batch_size,
#                  num_workers=0, *args, **kwargs):
#         train_indices, val_indices, test_indices = self.create_random_indices(val_split, random_seed)

#         # ให้ sampler ใช้ generator ที่ seed ไว้ -> ลำดับข้อมูลคงที่ไม่ขึ้นกับ global RNG
#         g_train = torch.Generator(); g_train.manual_seed(random_seed)
#         g_val = torch.Generator();   g_val.manual_seed(random_seed + 1)
#         g_test = torch.Generator();  g_test.manual_seed(random_seed + 2)

#         train_sampler = SubsetRandomSampler(train_indices, generator=g_train)
#         valid_sampler = SubsetRandomSampler(val_indices, generator=g_val)
#         test_sampler = SubsetRandomSampler(test_indices, generator=g_test)

#         g = torch.Generator()
#         g.manual_seed(random_seed)

#         common_kwargs = dict(
#             num_workers=num_workers,
#             generator=g,
#             collate_fn=self.collate_fn,
#         )
#         if num_workers > 0:
#             common_kwargs['worker_init_fn'] = seed_worker

#         train_loader = DataLoader(self.dataset_train, batch_size=batch_size,
#                                   sampler=train_sampler, **common_kwargs)
#         validation_loader = DataLoader(self.dataset_val, batch_size=batch_size,
#                                        sampler=valid_sampler, **common_kwargs)
#         test_loader = DataLoader(self.dataset_test,
#                                  sampler=test_sampler, **common_kwargs)

#         print(f"train={len(train_indices)}  val={len(val_indices)}  test={len(test_indices)} images")
#         return train_loader, validation_loader, test_loader

#     def create_random_indices(self, val_split, random_seed=42):
#         n_images = len(self.dataset_train.img_names)
#         all_indices = list(range(n_images))

#         rng = random.Random(random_seed)
#         rng.shuffle(all_indices)

#         train_val_split = int(n_images * 0.9)
#         train_val_indices = all_indices[:train_val_split]
#         test_indices = all_indices[train_val_split:]

#         split_index = int(len(train_val_indices) * (1 - val_split))
#         train_indices = train_val_indices[:split_index]
#         val_indices = train_val_indices[split_index:]

#         return train_indices, val_indices, test_indices


# class CustomDataset(Dataset):
#     def __init__(self, type_ds, img_dir, lab_dir, max_lab, img_size, shuffle=True, transform=None):
#         self.img_dir = img_dir
#         self.lab_dir = lab_dir
#         self.img_size = img_size
#         self.shuffle = shuffle
#         self.type_ds = type_ds
#         self.img_names = self.get_image_names()
#         self.img_paths = self.get_image_paths()
#         self.lab_paths = self.get_lab_paths()
#         self.max_n_labels = max_lab
#         self.transform = transform

#     def __len__(self):
#         return len(self.img_names)

#     def __getitem__(self, idx):
#         img_path = os.path.join(self.img_dir, self.img_names[idx])
#         lab_path = os.path.join(self.lab_dir, self.img_names[idx]).replace('.jpg', '.txt').replace('.png', '.txt')

#         image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
#         label = np.loadtxt(lab_path, ndmin=2)
#         zeros = np.zeros((len(label), 1)) + 0.00001
#         ones = np.ones((len(label), 1))
#         label[:, [3, 4]] = label[:, [3, 4]] - 0.01
#         label[:, [3]] = np.minimum(ones, np.maximum(zeros, label[:, [3]]))
#         label[:, [4]] = np.minimum(ones, np.maximum(zeros, label[:, [4]]))

#         transformed = self.transform(image=image, bboxes=label[:, 1:], class_labels=label[:, 0])
#         image = transformed['image'].float()
#         bboxes = transformed['bboxes']
#         labels = transformed['class_labels']

#         merged_labels = np.array([np.concatenate(([np.array(labels[i])], np.array(bboxes[i]))) for i in range(0, len(labels))])
#         return image, merged_labels, self.img_names[idx]

#     def get_image_names(self):
#         png_images = fnmatch.filter(os.listdir(self.img_dir), '*.png')
#         jpg_images = fnmatch.filter(os.listdir(self.img_dir), '*.jpg')
#         return sorted(png_images + jpg_images)

#     def get_image_paths(self):
#         return [os.path.join(self.img_dir, n) for n in self.img_names]

#     def get_lab_paths(self):
#         return [os.path.join(self.lab_dir, n).replace('.jpg', '.txt').replace('.png', '.txt') for n in self.img_names]

#     def pad_lab(self, lab):
#         pad_size = self.max_n_labels - lab.shape[0]
#         if pad_size > 0:
#             padded_lab = F.pad(lab, [0, 0, 0, pad_size], value=-1)
#         else:
#             padded_lab = lab
#         return padded_lab


import cv2
import fnmatch
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, SubsetRandomSampler
import numpy as np
from torch.utils.data import Dataset
import random


# ── ต้องอยู่ระดับบนสุดของไฟล์ (module-level) ไม่ใช่ nested function ──
# เพื่อให้ Windows spawn multiprocessing pickle ได้
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class SplitDatasetCombined_BDD:
    def __init__(self, img_dir, lab_dir, max_lab, img_size, transform=None, collate_fn=None,
                 val_transform=None):
        """
        val_transform: transform สำหรับ val/test (เช่นแค่ resize ไม่มี random aug)
                       ถ้าไม่ส่ง (None) จะใช้ transform เดียวกับ train เหมือนโค้ดเดิม
        """
        if val_transform is None:
            val_transform = transform

        self.dataset_train = CustomDataset(type_ds='train',
                                           img_dir=img_dir,
                                           lab_dir=lab_dir,
                                           max_lab=max_lab,
                                           img_size=img_size,
                                           transform=transform)
        self.dataset_val = CustomDataset(type_ds='val',
                                         img_dir=img_dir,
                                         lab_dir=lab_dir,
                                         max_lab=max_lab,
                                         img_size=img_size,
                                         transform=val_transform)
        self.dataset_test = CustomDataset(type_ds='test',
                                          img_dir=img_dir,
                                          lab_dir=lab_dir,
                                          max_lab=max_lab,
                                          img_size=img_size,
                                          transform=val_transform)
        self.img_dir = img_dir
        self.collate_fn = collate_fn

    def __call__(self, val_split, shuffle_dataset, random_seed, batch_size,
                 num_workers=0, split_seed=None, *args, **kwargs):
        """
        random_seed: seed ของการเทรน -> ลำดับ batch (sampler generator)
        split_seed : seed ของการแบ่ง train/val/test (None = ใช้ random_seed เหมือนเดิม)
                     ล็อกค่านี้ไว้ เพื่อให้ทุก training seed ใช้ภาพ test ชุดเดียวกัน
        """
        if split_seed is None:
            split_seed = random_seed
        train_indices, val_indices, test_indices = self.create_random_indices(val_split, split_seed)

        # ให้ sampler ใช้ generator ที่ seed ไว้ -> ลำดับข้อมูลคงที่ไม่ขึ้นกับ global RNG
        g_train = torch.Generator(); g_train.manual_seed(random_seed)
        g_val = torch.Generator();   g_val.manual_seed(random_seed + 1)
        g_test = torch.Generator();  g_test.manual_seed(random_seed + 2)

        train_sampler = SubsetRandomSampler(train_indices, generator=g_train)
        valid_sampler = SubsetRandomSampler(val_indices, generator=g_val)
        test_sampler = SubsetRandomSampler(test_indices, generator=g_test)

        g = torch.Generator()
        g.manual_seed(random_seed)

        common_kwargs = dict(
            num_workers=num_workers,
            generator=g,
            collate_fn=self.collate_fn,
        )
        if num_workers > 0:
            common_kwargs['worker_init_fn'] = seed_worker

        train_loader = DataLoader(self.dataset_train, batch_size=batch_size,
                                  sampler=train_sampler, **common_kwargs)
        validation_loader = DataLoader(self.dataset_val, batch_size=batch_size,
                                       sampler=valid_sampler, **common_kwargs)
        test_loader = DataLoader(self.dataset_test,
                                 sampler=test_sampler, **common_kwargs)

        print(f"train={len(train_indices)}  val={len(val_indices)}  test={len(test_indices)} images")
        return train_loader, validation_loader, test_loader

    def create_random_indices(self, val_split, random_seed=42):
        n_images = len(self.dataset_train.img_names)
        all_indices = list(range(n_images))

        rng = random.Random(random_seed)
        rng.shuffle(all_indices)

        train_val_split = int(n_images * 0.9)
        train_val_indices = all_indices[:train_val_split]
        test_indices = all_indices[train_val_split:]

        split_index = int(len(train_val_indices) * (1 - val_split))
        train_indices = train_val_indices[:split_index]
        val_indices = train_val_indices[split_index:]

        return train_indices, val_indices, test_indices


class CustomDataset(Dataset):
    def __init__(self, type_ds, img_dir, lab_dir, max_lab, img_size, shuffle=True, transform=None):
        self.img_dir = img_dir
        self.lab_dir = lab_dir
        self.img_size = img_size
        self.shuffle = shuffle
        self.type_ds = type_ds
        self.img_names = self.get_image_names()
        self.img_paths = self.get_image_paths()
        self.lab_paths = self.get_lab_paths()
        self.max_n_labels = max_lab
        self.transform = transform

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_names[idx])
        lab_path = os.path.join(self.lab_dir, self.img_names[idx]).replace('.jpg', '.txt').replace('.png', '.txt')

        image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        label = np.loadtxt(lab_path, ndmin=2)
        zeros = np.zeros((len(label), 1)) + 0.00001
        ones = np.ones((len(label), 1))
        label[:, [3, 4]] = label[:, [3, 4]] - 0.01
        label[:, [3]] = np.minimum(ones, np.maximum(zeros, label[:, [3]]))
        label[:, [4]] = np.minimum(ones, np.maximum(zeros, label[:, [4]]))

        transformed = self.transform(image=image, bboxes=label[:, 1:], class_labels=label[:, 0])
        image = transformed['image'].float()
        bboxes = transformed['bboxes']
        labels = transformed['class_labels']

        merged_labels = np.array([np.concatenate(([np.array(labels[i])], np.array(bboxes[i]))) for i in range(0, len(labels))])
        return image, merged_labels, self.img_names[idx]

    def get_image_names(self):
        png_images = fnmatch.filter(os.listdir(self.img_dir), '*.png')
        jpg_images = fnmatch.filter(os.listdir(self.img_dir), '*.jpg')
        return sorted(png_images + jpg_images)

    def get_image_paths(self):
        return [os.path.join(self.img_dir, n) for n in self.img_names]

    def get_lab_paths(self):
        return [os.path.join(self.lab_dir, n).replace('.jpg', '.txt').replace('.png', '.txt') for n in self.img_names]

    def pad_lab(self, lab):
        pad_size = self.max_n_labels - lab.shape[0]
        if pad_size > 0:
            padded_lab = F.pad(lab, [0, 0, 0, pad_size], value=-1)
        else:
            padded_lab = lab
        return padded_lab