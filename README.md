# CSE 337 Final Project 
This Readme contains all the code used to produce results for my final project.  The code was written by Tedd Stabolepszy.  Each folder contains a method that was used during the project:

  1. `Controller_Truck` - Set up the envirnoment and mapped acceleration to the arrow keys to test the truck 
  2. `Single_Obs_QNN` - Used QNN-learning to solve the problem with one obstacle
  3. `Multi_Obs_QNN` - Used Used QNN-learning to solve the problem with two obstacles (FAILED ATTEMPT)
  4. `Multi_Obs_MPC_Random_Shooting` - Used MPC Random shooting to solve the two obstacle map (warm up for MPPI)
  5. `Mutli_Obs_MPPI_Simplified` - Used MPPI Simplified to solve the multi obstacle map


## How to Create the Python Environment (MAC - Silicon/Arm 64)

Run the Following in terminal: 

```bash
conda create -n truck-gym-env \
  -c conda-forge \
  python=3.11 \
  pybullet \
  gymnasium \
  numpy \
  pynput
```

```bash
conda activate truck-gym-env
```

```bash
conda install matplotlib
```

```bash
conda install -c pytorch pytorch torchvision torchaudio
```