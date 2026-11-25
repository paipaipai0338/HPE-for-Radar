from typing import Tuple
import torch
from utils.skeleton import get_pose_layout


def get_mpjpe(pre: torch.tensor, gt:torch.tensor, type:str='coco') -> torch.tensor:
    assert pre.shape == gt.shape, 'pre and gt do not have same shape'
    common_shape = gt.shape
    num_joint = len(get_pose_layout(type.lower())['names'])
    assert pre.shape[-2:] == (num_joint, 3), 'pre has wrong shape, epxected ({}, 3), but got {}'.format(num_joint, pre.shape)
    assert gt.shape[-2:] == (num_joint, 3), 'gt has wrong shape, epxected ({}, 3), but got {}'.format(num_joint, gt.shape)

    mpjpe = torch.mean(torch.norm(pre - gt, dim=-1), dim=-1)
    assert mpjpe.shape == common_shape[:-2], 'the finnal results has wrong shape' 
    return mpjpe


def get_bone_length(pre: torch.tensor, gt:torch.tensor, type:str, return_all=False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert pre.shape == gt.shape, 'pre and gt do not have same shape'
    common_shape = gt.shape
    layout = get_pose_layout(type.lower())
    num_joint = len(layout['names'])
    skeleton = layout['edges']
    assert pre.shape[-2:] == (num_joint, 3), 'pre has wrong shape, epxected ({}, 3), but got {}'.format(num_joint, pre.shape)
    assert gt.shape[-2:] == (num_joint, 3), 'gt has wrong shape, epxected ({}, 3), but got {}'.format(num_joint, gt.shape)
    pre_bone_length, gt_bone_length = [], []
    for s in skeleton:
        start, end = s
        pre_bone_length.append(torch.norm(pre[..., start, :] - pre[..., end, :], dim=-1))
        gt_bone_length.append(torch.norm(gt[..., start, :] - gt[..., end, :], dim=-1))
    pre_bone_length = torch.stack(pre_bone_length, dim=-1)
    gt_bone_length = torch.stack(gt_bone_length, dim=-1)
    
    bone_length_error = torch.norm(pre_bone_length - gt_bone_length, dim=-1)

    assert bone_length_error.shape == common_shape[:-2], 'the finnal results has wrong shape' 
    if return_all:
        return pre_bone_length, gt_bone_length, bone_length_error
    else:
        return bone_length_error

