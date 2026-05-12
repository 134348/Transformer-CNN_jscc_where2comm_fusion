# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>
# License: TDG-Attribution-NonCommercial-NoDistrib

"""
Dataset class for intermediate fusion
"""
import os
import random
import math
import warnings
import json
import hashlib
from collections import OrderedDict

import yaml
import numpy as np
import torch

import opencood.data_utils.datasets
import opencood.data_utils.post_processor as post_processor
from opencood.utils import box_utils
from opencood.data_utils.datasets import basedataset
from opencood.data_utils.pre_processor import build_preprocessor
from opencood.utils.pcd_utils import \
    mask_points_by_range, mask_ego_points, shuffle_points, \
    downsample_lidar_minimum
from opencood.utils.transformation_utils import x1_to_x2


try:
    YAML_LOADER = yaml.CLoader
except AttributeError:
    YAML_LOADER = yaml.SafeLoader


class IntermediateFusionDataset(basedataset.BaseDataset):
    """
    This class is for intermediate fusion where each vehicle transmit the
    deep features to ego.
    """
    def __init__(self, params, visualize, train=True):
        super(IntermediateFusionDataset, self). \
            __init__(params, visualize, train)

        # if project first, cav's lidar will first be projected to
        # the ego's coordinate frame. otherwise, the feature will be
        # projected instead.
        self.proj_first = True
        if 'proj_first' in params['fusion']['args'] and \
            not params['fusion']['args']['proj_first']:
            self.proj_first = False

        # whether there is a time delay between the time that cav project
        # lidar to ego and the ego receive the delivered feature
        self.cur_ego_pose_flag = True if 'cur_ego_pose_flag' not in \
            params['fusion']['args'] else \
            params['fusion']['args']['cur_ego_pose_flag']

        self.pre_processor = build_preprocessor(params['preprocess'],
                                                train)
        self.post_processor = post_processor.build_postprocessor(
            params['postprocess'],
            train)

        comm_scene_filter = params.get('comm_scene_filter', {})
        self.comm_scene_filter_enabled = comm_scene_filter.get('enabled', False)
        self.comm_scene_min_valid_cavs = int(comm_scene_filter.get('min_valid_cavs', 2))
        self.comm_scene_max_kept_cavs = int(comm_scene_filter.get('max_kept_cavs', 2))

        if self.comm_scene_filter_enabled:
            if self.comm_scene_min_valid_cavs < 2:
                raise ValueError('comm_scene_filter requires min_valid_cavs >= 2')
            if self.comm_scene_max_kept_cavs != 2:
                raise ValueError('comm_scene_filter currently supports max_kept_cavs == 2 only')
            if self.async_flag or self.loc_err_flag:
                warnings.warn('comm_scene_filter counts CAVs from YAML poses; async/loc_err settings may change the effective communication set.')
            self.filtered_indices = self.build_filtered_indices()
            kept = len(self.filtered_indices)
            total = self.raw_sample_count
            split_name = 'train' if self.train else os.path.basename(self.params['validate_dir'].rstrip('/'))
            ratio = kept / total if total else 0.0
            print(f'comm_scene_filter[{split_name}]: kept {kept}/{total} ({ratio:.2%}) samples')

    def get_filtered_indices_cache_path(self):
        split_dir = self.params['root_dir'] if self.train else self.params['validate_dir']
        cache_key_payload = {
            'split_dir': os.path.abspath(split_dir),
            'com_range': opencood.data_utils.datasets.COM_RANGE,
            'min_valid_cavs': self.comm_scene_min_valid_cavs,
            'max_kept_cavs': self.comm_scene_max_kept_cavs,
            'async_flag': self.async_flag,
            'loc_err_flag': self.loc_err_flag,
            'max_cav': self.max_cav,
            'raw_sample_count': self.raw_sample_count,
        }
        cache_key = hashlib.sha1(
            json.dumps(cache_key_payload, sort_keys=True).encode('utf-8')
        ).hexdigest()
        cache_root = os.path.join(os.path.expanduser('~'), '.cache', 'opencood',
                                  'comm_scene_filter')
        os.makedirs(cache_root, exist_ok=True)
        split_name = 'train' if self.train else os.path.basename(split_dir.rstrip('/'))
        return os.path.join(cache_root, f'{split_name}_{cache_key}.npz')

    def load_filtered_indices_from_cache(self, cache_path):
        if not os.path.exists(cache_path):
            return None
        with np.load(cache_path, allow_pickle=False) as cache:
            if 'indices' not in cache:
                return None
            return cache['indices'].astype(np.int64).tolist()

    def save_filtered_indices_to_cache(self, cache_path, filtered_indices):
        np.savez_compressed(cache_path,
                            indices=np.asarray(filtered_indices, dtype=np.int64))

    def count_valid_cavs_for_sample(self, idx):
        if self.async_flag or self.loc_err_flag:
            base_data_dict = self.retrieve_base_data(idx, cur_ego_pose_flag=self.cur_ego_pose_flag)
            selected_cavs, _, _ = self.select_valid_cavs(base_data_dict)
            return len(selected_cavs)

        _, scenario_database, _, timestamp_key = self.get_sample_metadata(idx)
        ego_lidar_pose = None
        cav_poses = []
        for cav_id, cav_content in scenario_database.items():
            with open(cav_content[timestamp_key]['yaml'], 'r') as yaml_stream:
                lidar_pose = yaml.load(yaml_stream, Loader=YAML_LOADER)['lidar_pose']
            cav_poses.append((cav_id, lidar_pose))
            if cav_content['ego']:
                ego_lidar_pose = lidar_pose

        assert ego_lidar_pose is not None

        valid_cav_count = 0
        for _, lidar_pose in cav_poses:
            distance = math.sqrt((lidar_pose[0] - ego_lidar_pose[0]) ** 2 +
                                 (lidar_pose[1] - ego_lidar_pose[1]) ** 2)
            if distance <= opencood.data_utils.datasets.COM_RANGE:
                valid_cav_count += 1
        return valid_cav_count

    def build_filtered_indices(self):
        cache_path = self.get_filtered_indices_cache_path()
        cached_indices = self.load_filtered_indices_from_cache(cache_path)
        if cached_indices is not None:
            print(f'comm_scene_filter cache hit: {cache_path}')
            return cached_indices

        filtered_indices = []
        for raw_idx in range(self.raw_sample_count):
            valid_cav_count = self.count_valid_cavs_for_sample(raw_idx)
            if valid_cav_count >= self.comm_scene_min_valid_cavs:
                filtered_indices.append(raw_idx)
        self.save_filtered_indices_to_cache(cache_path, filtered_indices)
        print(f'comm_scene_filter cache saved: {cache_path}')
        return filtered_indices

    def select_valid_cavs(self, base_data_dict, max_cavs=None):
        ego_id = -1
        ego_lidar_pose = []
        for cav_id, cav_content in base_data_dict.items():
            if cav_content['ego']:
                ego_id = cav_id
                ego_lidar_pose = cav_content['params']['lidar_pose']
                break

        assert ego_id != -1
        assert len(ego_lidar_pose) > 0

        selected_base_data_dict = OrderedDict()
        for cav_id, cav_content in base_data_dict.items():
            distance = math.sqrt((cav_content['params']['lidar_pose'][0] - ego_lidar_pose[0]) ** 2 +
                                 (cav_content['params']['lidar_pose'][1] - ego_lidar_pose[1]) ** 2)
            if distance > opencood.data_utils.datasets.COM_RANGE:
                continue
            selected_base_data_dict[cav_id] = cav_content
            if max_cavs is not None and len(selected_base_data_dict) >= max_cavs:
                break

        return selected_base_data_dict, ego_id, ego_lidar_pose

    def __getitem__(self, idx):
        base_data_dict = self.retrieve_base_data(idx,
                                                 cur_ego_pose_flag=self.cur_ego_pose_flag)

        max_cavs = self.comm_scene_max_kept_cavs if self.comm_scene_filter_enabled else None
        base_data_dict, ego_id, ego_lidar_pose = self.select_valid_cavs(
            base_data_dict,
            max_cavs=max_cavs
        )

        if self.comm_scene_filter_enabled and len(base_data_dict) < self.comm_scene_min_valid_cavs:
            raise ValueError(f'Filtered sample {idx} has only {len(base_data_dict)} valid CAVs.')

        processed_data_dict = OrderedDict()
        processed_data_dict['ego'] = {}

        assert ego_id == list(base_data_dict.keys())[0], \
            "The first element in the OrderedDict must be ego"

        pairwise_t_matrix = \
            self.get_pairwise_transformation(base_data_dict,
                                             self.max_cav)

        processed_features = []
        object_stack = []
        object_id_stack = []

        # prior knowledge for time delay correction and indicating data type
        # (V2V vs V2i)
        velocity = []
        time_delay = []
        infra = []
        spatial_correction_matrix = []

        if self.visualize:
            projected_lidar_stack = []

        # loop over all selected CAVs to process information
        for cav_id, selected_cav_base in base_data_dict.items():
            selected_cav_processed = self.get_item_single_car(
                selected_cav_base,
                ego_lidar_pose)

            object_stack.append(selected_cav_processed['object_bbx_center'])
            object_id_stack += selected_cav_processed['object_ids']
            processed_features.append(
                selected_cav_processed['processed_features'])

            velocity.append(selected_cav_processed['velocity'])
            time_delay.append(float(selected_cav_base['time_delay']))
            # this is only useful when proj_first = True, and communication
            # delay is considered. Right now only V2X-ViT utilizes the
            # spatial_correction. There is a time delay when the cavs project
            # their lidar to ego and when the ego receives the feature, and
            # this variable is used to correct such pose difference (ego_t-1 to
            # ego_t)
            spatial_correction_matrix.append(
                selected_cav_base['params']['spatial_correction_matrix'])
            infra.append(1 if int(cav_id) < 0 else 0)

            if self.visualize:
                projected_lidar_stack.append(
                    selected_cav_processed['projected_lidar'])

        # exclude all repetitive objects
        unique_indices = \
            [object_id_stack.index(x) for x in set(object_id_stack)]
        object_stack = np.vstack(object_stack)
        object_stack = object_stack[unique_indices]

        # make sure bounding boxes across all frames have the same number
        object_bbx_center = \
            np.zeros((self.params['postprocess']['max_num'], 7))
        mask = np.zeros(self.params['postprocess']['max_num'])
        object_bbx_center[:object_stack.shape[0], :] = object_stack
        mask[:object_stack.shape[0]] = 1

        # merge preprocessed features from different cavs into the same dict
        cav_num = len(processed_features)
        if self.comm_scene_filter_enabled and cav_num != self.comm_scene_max_kept_cavs:
            raise AssertionError(f'Expected cav_num == {self.comm_scene_max_kept_cavs}, got {cav_num}')
        merged_feature_dict = self.merge_features_to_dict(processed_features)

        # generate the anchor boxes
        anchor_box = self.post_processor.generate_anchor_box()

        # generate targets label
        label_dict = \
            self.post_processor.generate_label(
                gt_box_center=object_bbx_center,
                anchors=anchor_box,
                mask=mask)

        # pad dv, dt, infra to max_cav
        velocity = velocity + (self.max_cav - len(velocity)) * [0.]
        time_delay = time_delay + (self.max_cav - len(time_delay)) * [0.]
        infra = infra + (self.max_cav - len(infra)) * [0.]
        spatial_correction_matrix = np.stack(spatial_correction_matrix)
        padding_eye = np.tile(np.eye(4)[None],(self.max_cav - len(
                                               spatial_correction_matrix),1,1))
        spatial_correction_matrix = np.concatenate([spatial_correction_matrix,
                                                   padding_eye], axis=0)

        processed_data_dict['ego'].update(
            {'object_bbx_center': object_bbx_center,
             'object_bbx_mask': mask,
             'object_ids': [object_id_stack[i] for i in unique_indices],
             'anchor_box': anchor_box,
             'processed_lidar': merged_feature_dict,
             'label_dict': label_dict,
             'cav_num': cav_num,
             'velocity': velocity,
             'time_delay': time_delay,
             'infra': infra,
             'spatial_correction_matrix': spatial_correction_matrix,
             'pairwise_t_matrix': pairwise_t_matrix})

        if self.visualize:
            processed_data_dict['ego'].update({'origin_lidar':
                np.vstack(
                    projected_lidar_stack)})
        return processed_data_dict

    def get_item_single_car(self, selected_cav_base, ego_pose):
        """
        Project the lidar and bbx to ego space first, and then do clipping.

        Parameters
        ----------
        selected_cav_base : dict
            The dictionary contains a single CAV's raw information.
        ego_pose : list
            The ego vehicle lidar pose under world coordinate.

        Returns
        -------
        selected_cav_processed : dict
            The dictionary contains the cav's processed information.
        """
        selected_cav_processed = {}

        # calculate the transformation matrix
        transformation_matrix = \
            selected_cav_base['params']['transformation_matrix']

        # retrieve objects under ego coordinates
        object_bbx_center, object_bbx_mask, object_ids = \
            self.post_processor.generate_object_center([selected_cav_base],
                                                       ego_pose)

        # filter lidar
        lidar_np = selected_cav_base['lidar_np']
        lidar_np = shuffle_points(lidar_np)
        # remove points that hit itself
        lidar_np = mask_ego_points(lidar_np)
        # project the lidar to ego space
        if self.proj_first:
            lidar_np[:, :3] = \
                box_utils.project_points_by_matrix_torch(lidar_np[:, :3],
                                                         transformation_matrix)
        lidar_np = mask_points_by_range(lidar_np,
                                        self.params['preprocess'][
                                            'cav_lidar_range'])
        processed_lidar = self.pre_processor.preprocess(lidar_np)

        # velocity
        velocity = selected_cav_base['params']['ego_speed']
        # normalize veloccity by average speed 30 km/h
        velocity = velocity / 30

        selected_cav_processed.update(
            {'object_bbx_center': object_bbx_center[object_bbx_mask == 1],
             'object_ids': object_ids,
             'projected_lidar': lidar_np,
             'processed_features': processed_lidar,
             'velocity': velocity})

        return selected_cav_processed

    @staticmethod
    def merge_features_to_dict(processed_feature_list):
        """
        Merge the preprocessed features from different cavs to the same
        dictionary.

        Parameters
        ----------
        processed_feature_list : list
            A list of dictionary containing all processed features from
            different cavs.

        Returns
        -------
        merged_feature_dict: dict
            key: feature names, value: list of features.
        """

        merged_feature_dict = OrderedDict()

        for i in range(len(processed_feature_list)):
            for feature_name, feature in processed_feature_list[i].items():
                if feature_name not in merged_feature_dict:
                    merged_feature_dict[feature_name] = []
                if isinstance(feature, list):
                    merged_feature_dict[feature_name] += feature
                else:
                    merged_feature_dict[feature_name].append(feature)

        return merged_feature_dict

    def collate_batch_train(self, batch):
        # Intermediate fusion is different the other two
        output_dict = {'ego': {}}

        object_bbx_center = []
        object_bbx_mask = []
        object_ids = []
        processed_lidar_list = []
        # used to record different scenario
        record_len = []
        label_dict_list = []

        # used for PriorEncoding for models
        velocity = []
        time_delay = []
        infra = []

        # pairwise transformation matrix
        pairwise_t_matrix_list = []

        # used for correcting the spatial transformation between delayed timestamp
        # and current timestamp
        spatial_correction_matrix_list = []

        if self.visualize:
            origin_lidar = []

        for i in range(len(batch)):
            ego_dict = batch[i]['ego']
            object_bbx_center.append(ego_dict['object_bbx_center'])
            object_bbx_mask.append(ego_dict['object_bbx_mask'])
            object_ids.append(ego_dict['object_ids'])

            processed_lidar_list.append(ego_dict['processed_lidar'])
            record_len.append(ego_dict['cav_num'])
            label_dict_list.append(ego_dict['label_dict'])
            pairwise_t_matrix_list.append(ego_dict['pairwise_t_matrix'])

            velocity.append(ego_dict['velocity'])
            time_delay.append(ego_dict['time_delay'])
            infra.append(ego_dict['infra'])
            spatial_correction_matrix_list.append(
                ego_dict['spatial_correction_matrix'])

            if self.visualize:
                origin_lidar.append(ego_dict['origin_lidar'])

        if self.comm_scene_filter_enabled and any(length != self.comm_scene_max_kept_cavs for length in record_len):
            raise AssertionError(f'Expected all record_len to equal {self.comm_scene_max_kept_cavs}, got {record_len}')
        # convert to numpy, (B, max_num, 7)
        object_bbx_center = torch.from_numpy(np.array(object_bbx_center))
        object_bbx_mask = torch.from_numpy(np.array(object_bbx_mask))

        # example: {'voxel_features':[np.array([1,2,3]]),
        # np.array([3,5,6]), ...]}
        merged_feature_dict = self.merge_features_to_dict(processed_lidar_list)
        processed_lidar_torch_dict = \
            self.pre_processor.collate_batch(merged_feature_dict)
        # [2, 3, 4, ..., M], M <= max_cav
        record_len = torch.from_numpy(np.array(record_len, dtype=int))
        label_torch_dict = \
            self.post_processor.collate_batch(label_dict_list)

        # (B, max_cav)
        velocity = torch.from_numpy(np.array(velocity))
        time_delay = torch.from_numpy(np.array(time_delay))
        infra = torch.from_numpy(np.array(infra))
        spatial_correction_matrix_list = \
            torch.from_numpy(np.array(spatial_correction_matrix_list))
        # (B, max_cav, 3)
        prior_encoding = \
            torch.stack([velocity, time_delay, infra], dim=-1).float()
        # (B, max_cav)
        pairwise_t_matrix = torch.from_numpy(np.array(pairwise_t_matrix_list))

        # object id is only used during inference, where batch size is 1.
        # so here we only get the first element.
        output_dict['ego'].update({'object_bbx_center': object_bbx_center,
                                   'object_bbx_mask': object_bbx_mask,
                                   'processed_lidar': processed_lidar_torch_dict,
                                   'record_len': record_len,
                                   'label_dict': label_torch_dict,
                                   'object_ids': object_ids[0],
                                   'prior_encoding': prior_encoding,
                                   'spatial_correction_matrix': spatial_correction_matrix_list,
                                   'pairwise_t_matrix': pairwise_t_matrix})

        if self.visualize:
            origin_lidar = \
                np.array(downsample_lidar_minimum(pcd_np_list=origin_lidar))
            origin_lidar = torch.from_numpy(origin_lidar)
            output_dict['ego'].update({'origin_lidar': origin_lidar})

        return output_dict

    def collate_batch_test(self, batch):
        output_dict = self.collate_batch_train(batch)
        output_dict['ego']['object_ids'] = [
            sample['ego']['object_ids'] for sample in batch
        ]

        # check if anchor box in the batch
        if batch[0]['ego']['anchor_box'] is not None:
            output_dict['ego'].update({'anchor_box':
                torch.from_numpy(np.array(
                    batch[0]['ego'][
                        'anchor_box']))})

        # save the transformation matrix (4, 4) to ego vehicle
        transformation_matrix_torch = \
            torch.from_numpy(np.identity(4)).float()
        output_dict['ego'].update({'transformation_matrix':
                                       transformation_matrix_torch})

        return output_dict

    @staticmethod
    def _slice_batch_value(value, batch_idx, batch_size, keep_batch_dim=False):
        if torch.is_tensor(value) and value.dim() > 0 and value.shape[0] == batch_size:
            return value[batch_idx:batch_idx + 1] if keep_batch_dim else value[batch_idx]
        return value

    def _build_single_postprocess_dicts(self, data_dict, output_dict, batch_idx):
        batch_size = int(data_dict['ego']['record_len'].shape[0])
        ego_data = data_dict['ego']
        ego_output = output_dict['ego']

        object_ids = ego_data['object_ids']
        if isinstance(object_ids, list) and len(object_ids) == batch_size:
            object_ids = object_ids[batch_idx]

        single_data = {'ego': {
            'object_bbx_center': self._slice_batch_value(
                ego_data['object_bbx_center'], batch_idx, batch_size),
            'object_bbx_mask': self._slice_batch_value(
                ego_data['object_bbx_mask'], batch_idx, batch_size),
            'object_ids': object_ids,
            'anchor_box': ego_data['anchor_box'],
            'transformation_matrix': ego_data['transformation_matrix']
        }}

        single_output = {'ego': {}}
        for key, value in ego_output.items():
            single_output['ego'][key] = self._slice_batch_value(
                value, batch_idx, batch_size, keep_batch_dim=True
            )

        return single_data, single_output

    def post_process_batch(self, data_dict, output_dict):
        batch_size = int(data_dict['ego']['record_len'].shape[0])
        results = []
        for batch_idx in range(batch_size):
            single_data, single_output = self._build_single_postprocess_dicts(
                data_dict, output_dict, batch_idx
            )
            results.append(self.post_process(single_data, single_output))
        return results

    def post_process(self, data_dict, output_dict):
        """
        Process the outputs of the model to 2D/3D bounding box.

        Parameters
        ----------
        data_dict : dict
            The dictionary containing the origin input data of model.

        output_dict :dict
            The dictionary containing the output of the model.

        Returns
        -------
        pred_box_tensor : torch.Tensor
            The tensor of prediction bounding box after NMS.
        gt_box_tensor : torch.Tensor
            The tensor of gt bounding box.
        """
        pred_box_tensor, pred_score = \
            self.post_processor.post_process(data_dict, output_dict)
        gt_box_tensor = self.post_processor.generate_gt_bbx(data_dict)

        return pred_box_tensor, pred_score, gt_box_tensor

    def get_pairwise_transformation(self, base_data_dict, max_cav):
        """
        Get pair-wise transformation matrix accross different agents.

        Parameters
        ----------
        base_data_dict : dict
            Key : cav id, item: transformation matrix to ego, lidar points.

        max_cav : int
            The maximum number of cav, default 5

        Return
        ------
        pairwise_t_matrix : np.array
            The pairwise transformation matrix across each cav.
            shape: (L, L, 4, 4)
        """
        pairwise_t_matrix = np.zeros((max_cav, max_cav, 4, 4))

        if self.proj_first:
            # if lidar projected to ego first, then the pairwise matrix
            # becomes identity
            pairwise_t_matrix[:, :] = np.identity(4)
        else:
            t_list = []

            # save all transformation matrix in a list in order first.
            for cav_id, cav_content in base_data_dict.items():
                t_list.append(cav_content['params']['transformation_matrix'])

            for i in range(len(t_list)):
                for j in range(len(t_list)):
                    # identity matrix to self
                    if i == j:
                        t_matrix = np.eye(4)
                        pairwise_t_matrix[i, j] = t_matrix
                        continue
                    # i->j: TiPi=TjPj, Tj^(-1)TiPi = Pj
                    t_matrix = np.dot(np.linalg.inv(t_list[j]), t_list[i])
                    pairwise_t_matrix[i, j] = t_matrix

        return pairwise_t_matrix
