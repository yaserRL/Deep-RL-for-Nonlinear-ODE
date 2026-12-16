import numpy as np
import gymnasium as gym
from gymnasium import spaces
import sys
import matlab.engine
from io import StringIO
from rl4ode.utils import flatten_dict


class SNLSOptEnv(gym.Env):
    def __init__(self, task_name="Becker_Science2010", log_scale=False):
        super(SNLSOptEnv, self).__init__()

        self.task_name = task_name
        print("Task Name: ", task_name)
        # First action is the relative tolerance, second action is the absolute tolerance
        if log_scale:
            self.action_space = spaces.Box(low=-12, high=-3, shape=(2,), dtype=np.float32)
        else:
            self.action_space = spaces.Box(low=1e-12, high=1e-3, shape=(2,), dtype=np.float32)

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(16,), dtype=np.float32)
        self.cur_state = dict()
        self.previous_error = 0
        self.step_count = 0
        # self.max_steps = max_steps
        self.use_log_scale = log_scale
        self.eng = matlab.engine.start_matlab()
        self._init_matlab_engine()
        self.init_rtol = self.eng.eval("ar.config.rtol")
        self.init_atol = self.eng.eval("ar.config.atol")
    
    def _init_matlab_engine(self):
        # setup of d2d and customizations
        self.eng.addpath("d2d/arFramework3")
        self.eng.eval("arCreateInitUser('C03_RL_Agent')", nargout=0)
        self.eng.arInit(nargout=0)
        self.eng.addpath("stepwise_snls/")

        # Load previously compiled model (or compile it)
        self.eng.cd("d2d/arFramework3/Examples/" + self.task_name)
        searchPattern = "compiled4RL"
        out = StringIO()
        err = StringIO()
        didLoad = self.eng.eval(f"arLoadLatest('{searchPattern}')", stdout=out, stderr=err)
        if not didLoad or "Please compile" in out.getvalue() or not err.getvalue()=="":
            print("No compiled model found. Compiling the model now. This may take a while.")
            self.eng.Setup(nargout=0)
            self.eng.eval(f"arSave('{searchPattern}')", nargout=0)
            print("Model compiled and saved successfully.")
        else:
            print("Model loaded successfully.")

        # use default d2d configs (delete and re-init fields)
        self.eng.eval("ar = rmfield(ar, 'config')", nargout=0)
        self.eng.eval("ar = arInitFields(ar)", nargout=0)
        # deactivate heuristic ODE solver restart
        self.eng.eval("ar.config.nCVRestart = 1", nargout=0)  

        # Save the initial ode parameter
        self.init_ode_param = self.eng.eval("ar.p", nargout=1)

    
    def parse_snls_optim_output(self, optim_data):
        # TODO: Baohe: This function is not properly implemented yet
        return optim_data

    def parse_snls_rl_output(self, rl_data):
        # Currently, the output is a dictionary which contains the following keys:
        # dict_keys(['iter', 'degen', 'delta', 'ex', 'EXITFLAG', 'nrmsx', 'optnrm',
        # 'val', 'oval', 'diff', 'success', 'posdef', 'ratio', 'runtimeODE', 'whichDeltaUpdate', 'whichStep'])
        state = {}
        for key, value in rl_data.items():
            if key == 'success':
                state['success'] = 1
            elif key == 'EXITFLAG':
                state['EXITFLAG'] = value if not np.isnan(value) else 0
            else:
                state[key] = value
        return state
    
    def step(self, action):
        self.step_count += 1
        action = np.clip(action, self.action_space.low, self.action_space.high)
        if self.use_log_scale:
            action = 10.0 ** action
        self.apply_action_to_matlab(action)
        optim_out, rl_out = self.eng.arSnlsStep(nargout=2)
        rl_state = self.parse_snls_rl_output(rl_out)
        optim_state = self.parse_snls_optim_output(optim_out)
        self.cur_state = {**rl_state, **optim_state}
        
        reward = self.calculate_reward(rl_state, optim_state, action)
        
        terminated, truncated = self.is_done(rl_state, optim_state)

        # next_obs = flatten_dict(rl_state)
        next_obs = np.array([v for v in rl_state.values()])
        return next_obs, reward, terminated, truncated, {"EXITFLAG" : rl_state["EXITFLAG"]}
    
    def is_done(self, rl_state, optim_state):
        return rl_state["EXITFLAG"] > 0, False
    
    def calculate_reward(self, rl_state, optim_state, action):
        return 0

    def apply_action_to_matlab(self, action):
        if self.use_log_scale:
            action = np.exp(action)
        self.eng.eval(f"ar.config.rtol = {action[0]};", nargout=0)
        self.eng.eval(f"ar.config.atol = {action[1]};", nargout=0)

    def reset(self, seed=None):
        # Reset the environment
        print("Resetting the environment")
        self.eng.clear("arSnlsStep", nargout=0)
        
        # Reset ODE Parameter
        if seed is not None:
            self.eng.eval("ar.p = arRandomPars(1, %d) ;" %seed, nargout=0)
        else:
            seed = np.random.randint(low=0, high=2 ** 32 - 1)
            self.eng.eval("ar.p = arRandomPars(1, %d) ;" %seed, nargout=0)
        # self.eng.arReset(seed, nargout=0)
        # Clean up the workspace of matlab and reset all variables for python
        self.cur_state = np.zeros(16, dtype=np.float32)
        self.previous_error = None
        self.step_count = 0
        return self.cur_state, {}

    def render(self, mode='human'):
        raise NotImplementedError
    
    def close(self):
        self.eng.quit()
    

    # def step(self, action):
    #     self.step_count += 1
    #     if self.learn_residuals:
    #         # TODO: Baohe: Get the reference action from the matlab module
    #         reference_action = self.eng.get_reference_action()
    #         action = action + reference_action
    #     actual_tolerance = np.clip(action, self.action_space.low, self.action_space.high)
    #     #TODO: Baohe: the clipped actual_tolerance is never used, how do you then pass the value to the MATLAB?
    #     try:
    #         new_state, success, cost = self.eng.snls_step(actual_tolerance, nargout=3)
    #         self.update_state(new_state)
    #         reward = self.calculate_reward(new_state, success, cost, action)
    #         truncated = self.step_count >= self.max_steps
    #         info = {'ode_solver_success': success, 'cost_for_solving': cost}
    #         return self.cur_state, reward, False, truncated, info
    #     except Exception as e:
    #         print(f"Error during MATLAB interaction: {e}")
    #         return self.cur_state, -1.0, True, False, {'error': str(e)}


    # def calculate_reward(self, new_state, ode_solver_success, cost_for_solving, action):
    #     a, b, c, d = 2, 0.1, 0.5, 2
    #     shaping_weight_1, shaping_weight_2 = 0.3, 0.2
    #     reward_error_reduction = 0
    #     if 'error' in new_state:
    #         reward_error_reduction = max(0, self.previous_error - new_state['error'])
    #         self.previous_error = new_state['error']
    #     penalty_solver_failure = -d * cost_for_solving if not ode_solver_success else 0
    #     reward_small_time_step_success = b * (self.some_threshold - new_state.get('time_step', 0)) if 'time_step' in new_state and new_state.get('time_step', 0) < self.some_threshold else 0
    #     reward_convergence_rate = shaping_weight_1 * new_state.get('convergence_rate', 0)
    #     penalty_high_iteration_count = -shaping_weight_2 * new_state.get('iteration_count', 0)
    #     total_reward = (reward_error_reduction + reward_small_time_step_success + reward_convergence_rate - penalty_high_iteration_count - penalty_solver_failure)
    #     return total_reward
