"""Train ResNet18 from CACHED spectrogram PNGs; run independently."""
from revision_common import run_single_model

if __name__ == '__main__':
    run_single_model('resnet18', batch_size=8, learning_rate=0.001)
