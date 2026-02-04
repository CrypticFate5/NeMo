# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

import lightning.pytorch as pl
import torch
from lightning.pytorch import seed_everything
from omegaconf import OmegaConf
from nemo.collections.asr.models import WhisperSLRSpeakerModel
from nemo.core.config import hydra_runner
from nemo.utils import logging
from nemo.utils.exp_manager import exp_manager
import whisper
from whisper import log_mel_spectrogram

seed_everything(42,workers=True) # this is needed ref https://github.com/Lightning-AI/pytorch-lightning/issues/10947#issuecomment-1398068710
# https://github.com/Hatins/FAOD-master/issues/7 for hang
@hydra_runner(config_path=".", config_name="slr_whisper.yaml")
def main(cfg):

    logging.info(f'Hydra config: {OmegaConf.to_yaml(cfg)}')
    trainer = pl.Trainer(**cfg.trainer)
    log_dir = exp_manager(trainer, cfg.get("exp_manager", None))

    slr_model = WhisperSLRSpeakerModel(cfg=cfg.model, trainer=trainer)

    
    whisper_model = whisper.load_model("")

    slr_model.encoder.encoder.load_state_dict(whisper_model.encoder.state_dict(), strict=True)
    logging.info("Loaded encoder weights from Whisper tiny model into SLR model.")

    # slr_model_pt = WhisperSLRSpeakerModel.load_from_checkpoint("", map_location='cpu')

    # slr_model.load_state_dict(slr_model_pt.state_dict(), strict=True)
    # logging.info("Loaded SLR model from checkpoint.")

    # save labels to file
    if log_dir is not None:
        with open(os.path.join(log_dir, 'labels.txt'), 'w') as f:
            if slr_model.labels is not None:
                for label in slr_model.labels:
                    f.write(f'{label}\n')

    trainer.fit(slr_model)

    if not trainer.fast_dev_run:
        model_path = os.path.join(log_dir, '..', 'spkr.nemo')
        slr_model.save_to(model_path)

    torch.distributed.destroy_process_group()
    if hasattr(cfg.model, 'test_ds') and cfg.model.test_ds.manifest_filepath is not None:
        if trainer.is_global_zero:
            trainer = pl.Trainer(devices=1, accelerator=cfg.trainer.accelerator, strategy=cfg.trainer.strategy)
            if slr_model.prepare_test(trainer):
                trainer.test(slr_model)


if __name__ == '__main__':
    main()
