## How to Activate the Python env ##



conda create -n truck-gym-env \
  -c conda-forge \
  python=3.11 \
  pybullet \
  gymnasium \
  numpy \
  pynput
 
conda activate truck-gym-env

conda install matplotlib

conda install -c pytorch pytorch torchvision torchaudio