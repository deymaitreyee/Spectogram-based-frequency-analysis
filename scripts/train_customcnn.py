"""Train original Custom CNN from CACHED spectrogram PNGs; run independently."""
from revision_common import run_single_model

if __name__ == '__main__':
    run_single_model('customcnn', batch_size=8, learning_rate=0.001)
