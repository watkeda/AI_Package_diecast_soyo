from typing import Tuple
from tqdm import tqdm

import torch
from torch import tensor
from torch.utils.data import DataLoader
import timm

import numpy as np
from sklearn.metrics import roc_auc_score

from utils import GaussianBlur, get_coreset_idx_randomp, get_tqdm_params

from utils import PROGRESS_STATUS, TOTAL_BATCHES

import cv2
from pathlib import Path
import torch.nn.functional as F


class KNNExtractor(torch.nn.Module):
	def __init__(
		self,
		backbone_name : str = "resnet50",
		out_indices : Tuple = None,
		pool_last : bool = False,
	):
		super().__init__()

		self.feature_extractor = timm.create_model(
			backbone_name,
			out_indices=out_indices,
			features_only=True,
			pretrained=True,
		)
		for param in self.feature_extractor.parameters():
			param.requires_grad = False
		self.feature_extractor.eval()
		
		self.pool = torch.nn.AdaptiveAvgPool2d(1) if pool_last else None
		self.backbone_name = backbone_name # for results metadata
		self.out_indices = out_indices

		self.device = "cuda" if torch.cuda.is_available() else "cpu"
		self.feature_extractor = self.feature_extractor.to(self.device)
			
	def __call__(self, x: tensor):
		with torch.no_grad():
			feature_maps = self.feature_extractor(x.to("cpu"))
		feature_maps = [fmap.to("cpu") for fmap in feature_maps]
		if self.pool:
			# spit into fmaps and z
			return feature_maps[:-1], self.pool(feature_maps[-1])
		else:
			return feature_maps

	def fit(self, _: DataLoader):
		raise NotImplementedError

	def predict(self, _: tensor):
		raise NotImplementedError

	def evaluate(self, test_dl: DataLoader) -> Tuple[float, float]:
		"""Calls predict step for each test sample."""
		image_preds = []
		image_labels = []
		pixel_preds = []
		pixel_labels = []

		for sample, mask, label in tqdm(test_dl, **get_tqdm_params()):
			z_score, fmap = self.predict(sample)
			
			image_preds.append(z_score.numpy())
			image_labels.append(label)
			
			pixel_preds.extend(fmap.flatten().numpy())
			pixel_labels.extend(mask.flatten().numpy())
			
		image_labels = np.stack(image_labels)
		image_preds = np.stack(image_preds)

		image_rocauc = roc_auc_score(image_labels, image_preds)
		pixel_rocauc = roc_auc_score(pixel_labels, pixel_preds)

		return image_rocauc, pixel_rocauc

	def get_parameters(self, extra_params : dict = None) -> dict:
		return {
			"backbone_name": self.backbone_name,
			"out_indices": self.out_indices,
			**extra_params,
		}

class PatchCore(KNNExtractor):
	def __init__(
		self,
		f_coreset: float = 0.05, # fraction the number of training samples
		backbone_name : str = "resnet10",
		coreset_eps: float = 0.95, # sparse projection parameter
	):
		
		
		super().__init__(
			backbone_name=backbone_name,
			out_indices=(2,3),
		)
		self.f_coreset = f_coreset
		self.coreset_eps = coreset_eps
		self.average = torch.nn.AvgPool2d(3, stride=1)
		self.blur = GaussianBlur(4)
		self.n_reweight = 3

		self.patch_lib = []
		self.resize = None
		self.test_size = None

		

	def fit(self, train_dl):
		TOTAL_BATCHES.value = len(train_dl)  
		PROGRESS_STATUS.value = 0  
		print("pass")
		for i, (sample, _) in enumerate(tqdm(train_dl, **get_tqdm_params())):
			feature_maps = self(sample)

			if self.resize is None:
				largest_fmap_size = feature_maps[0].shape[-2:]
				self.resize = torch.nn.AdaptiveAvgPool2d(largest_fmap_size)
			resized_maps = [self.resize(self.average(fmap)) for fmap in feature_maps]
			patch = torch.cat(resized_maps, 1)
			patch = patch.reshape(patch.shape[1], -1).T

			self.patch_lib.append(patch)
			# print(f"Iteration {i}: patch shape = {patch.shape}")

			PROGRESS_STATUS.value = i + 1

		# print(f"Before cat: len(patch_lib) = {len(self.patch_lib)}")
		self.patch_lib = torch.cat(self.patch_lib, 0)
		# print(f"After cat: patch_lib shape = {self.patch_lib.shape}")

		if self.f_coreset < 1:
			self.coreset_idx = get_coreset_idx_randomp(
				self.patch_lib,
				n=int(self.f_coreset * self.patch_lib.shape[0]),
				eps=self.coreset_eps,
			)
			self.patch_lib = self.patch_lib[self.coreset_idx]

	def predict(self, sample, size):
		self.size = size
		# self.img_path = Path(__file__).parent.resolve() / "Images"
		# self.get_image_size(self.img_path/"test_size.png")
		feature_maps = self(sample)
		resized_maps = [self.resize(self.average(fmap)) for fmap in feature_maps]
		patch = torch.cat(resized_maps, 1)
		patch = patch.reshape(patch.shape[1], -1).T



		# L2正規化
		# patch_n    = F.normalize(patch, p=2, dim=1)          # (N, D)
		# lib_n      = F.normalize(self.patch_lib, p=2, dim=1) # (M, D)
		# dist = torch.cdist(patch_n, lib_n)

		dist = torch.cdist(patch, self.patch_lib)


		# kNN距離計算
		# min_val, _ = torch.min(dist, dim=1)

		
		topk_val, _ = torch.topk(dist, k=3, dim=1, largest=False)


		# スコアを合成
		a=0.5
		score = a * topk_val.mean(dim=1) + (1-a) * topk_val.max(dim=1).values

		# segmentation map
		s_map = score.view(1,1,*feature_maps[0].shape[-2:])
		# s_map = min_val.view(1,1,*feature_maps[0].shape[-2:])

		scale_factor = 2  # *倍にスケールアップ
		
		s_map = torch.nn.functional.interpolate(
			s_map, size=(self.size[1], self.size[0]), mode='bilinear'
		) * scale_factor

		score_np = (score.detach().cpu().numpy())*scale_factor

		return s_map, score_np


	def get_parameters(self):
		return super().get_parameters({
			"f_coreset": self.f_coreset,
			"n_reweight": self.n_reweight,
		})
