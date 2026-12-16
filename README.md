# Deep RL for nonlinear ODE models (RL4ODE)

A framework for using reinforcement learning to tune the solver tolerances while parameters of nonlinear ODE models are being
fitted. A recurrent PPO agent chooses the relative and absolute tolerance at each optimisation step, through a Gymnasium
environment connected to MATLAB and [Data2Dynamics](https://github.com/Data2Dynamics/d2d).

## Authors and origin

This is a copy of the current version of [2BH/RL4ODE](https://github.com/2BH/RL4ODE), a joint project of Baohe Zhang, Niklas
Neubrand and Yaser Kord at the University of Freiburg. Most of the code here was written by Baohe Zhang. The full history is in
the original repository. MIT licence, copyright 2024 Baohe Zhang.

## Status

Work in progress (last change: October 2024), with no published results. It needs MATLAB, Data2Dynamics and the
`stepwise_snls` repository, which is not public, so it does not run from this repository alone.

Known open points: the reward function is still a placeholder that returns 0, so no useful policy can be learned yet, and in
log-scale mode the action is converted twice before it reaches MATLAB.

# Installation
1. Install Conda Env, See instruction [here](https://docs.anaconda.com/miniconda/)
2. Create virtual environment by running
```bash
conda create -n ode python=3.10
```
3. Activate created env
```bash
conda activate ode
```
4. Navigate to work directory and clone the repo to work folder
```
cd ~/ws # Change to your own work directory
git clone git@github.com:2BH/RL4ODE.git
cd RL4ODE
git clone git@github.com:niklasneubrand/stepwise_snls.git
```
5. Install python dependencies from ``requirements.txt``
```
pip install -r requirements.txt
```
6. Setup your Matlab in VS Code by installing its (plug-in)[https://marketplace.visualstudio.com/items?itemName=MathWorks.language-matlab]
7. Confirm you have (D2D)[https://github.com/Data2Dynamics/d2d] installed in matlab by checking if you can run any commands they suggested.
8. Copy D2D folder to the project directory (assuming it's in the home directory)
```
cp -r ~/d2d/arFramework3 .
```
9. Try running training code
```
python -m rl4ode.scripts.train
```

# How to customize reward function
Modify ``rl4ode/envs/snls.py`` file. There is a function named ``calculate_reward`` for doing this purpose.

# How to change hyperparameters of PPO
under ``rl4ode/scripts/config/algorithm``, you find the corresponding algorithms' config file. Other configs of envs and trianing are also under ``rl4ode/scripts/config``

