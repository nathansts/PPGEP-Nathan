import time
import random
import math
import itertools

def grid_search(param_space, evaluate_model_func, datasets):
    print("\n--> Starting Grid Search...")
    start_time = time.time()
    
    keys, values = zip(*param_space.items())
    param_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    results = []
    for i, params in enumerate(param_combinations):
        print(f"  Testing {i+1}/{len(param_combinations)}: {params}...")
        mse = evaluate_model_func(params, datasets)
        results.append({'params': params, 'mse': mse})
        
    duration = time.time() - start_time
    best_result = min(results, key=lambda x: x['mse'])
    print(f"Grid Search finished in {duration:.2f} seconds.")
    return best_result, duration

def random_search(param_space, evaluate_model_func, datasets, n_iterations=10):
    print("\n--> Starting Random Search...")
    start_time = time.time()
    
    results = []
    for i in range(n_iterations):
        params = {key: random.choice(values) for key, values in param_space.items()}
        print(f"  Testing {i+1}/{n_iterations}: {params}...")
        mse = evaluate_model_func(params, datasets)
        results.append({'params': params, 'mse': mse})
        
    duration = time.time() - start_time
    best_result = min(results, key=lambda x: x['mse'])
    print(f"Random Search finished in {duration:.2f} seconds.")
    return best_result, duration

def simulated_annealing(param_space, evaluate_model_func, datasets, n_iterations=20, initial_temp=100, final_temp=1, alpha=0.9):
    print("\n--> Starting Simulated Annealing...")
    start_time = time.time()

    current_params = {key: random.choice(values) for key, values in param_space.items()}
    current_mse    = evaluate_model_func(current_params, datasets)
    best_params    = current_params
    best_mse       = current_mse
    current_temp   = initial_temp

    for i in range(n_iterations):
        neighbor_params = current_params.copy()
        param_to_change = random.choice(list(param_space.keys()))
        neighbor_params[param_to_change] = random.choice(param_space[param_to_change])
        
        print(f"  Iter {i+1}/{n_iterations}, Temp: {current_temp:.2f}, Testing: {neighbor_params}...")
        neighbor_mse = evaluate_model_func(neighbor_params, datasets)
        
        cost_diff = neighbor_mse - current_mse
        
        if cost_diff < 0 or random.uniform(0, 1) < math.exp(-cost_diff / current_temp):
            current_params = neighbor_params
            current_mse = neighbor_mse
        
        if current_mse < best_mse:
            best_params = current_params
            best_mse = current_mse
            
        current_temp *= alpha
        if current_temp < final_temp:
            break
            
    duration = time.time() - start_time
    best_result = {'params': best_params, 'mse': best_mse}
    print(f"Simulated Annealing finished in {duration:.2f} seconds.")
    return best_result, duration