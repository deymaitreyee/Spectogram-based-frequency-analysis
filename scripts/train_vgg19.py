"""Train VGG19 from CACHED spectrogram PNGs; run independently.
Uses frozen pretrained convolutional features by default to reduce training cost.
This is a different fine-tuning protocol from the original full VGG training;
set VGG_FREEZE_FEATURES=False in revision_common.py for the original protocol.
"""
from revision_common import run_single_model

if __name__ == '__main__':
    run_single_model('vgg19', batch_size=4, learning_rate=0.0001)
