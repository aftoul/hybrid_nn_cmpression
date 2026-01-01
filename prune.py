from functools import partial
import sys
import random
import time

import numpy as np

import mealpy

from problem import PruningProblem
from extra.utils import train, evaluate

from torch import optim, nn
import tqdm


def evaluate_solution(pruning_problem, solution, testloader, device):
    pruned_model = pruning_problem.get_pruned_model(solution)
    accuracy = evaluate(pruned_model, testloader, device, verbose=False)
    return accuracy


def solve(
        model, testloader, trainloader, algorithm, device,
        layers = None, multi_objective = False,
        loss_type = 'acc', min_svd = .75,
        min_prune = .75, min_flops = .75,
        criterion = None, learning_rate = 4e-4,
        initial_mean = .5, initial_std=.25,
        slimming_type = 'hybrid'
        ):
    while True:
        pruning_problem = PruningProblem(
            model, testloader,
            layer_classes = layers,
            multi_objective = multi_objective,
            loss_type = loss_type,
            min_svd = min_svd,
            min_prune = min_prune,
            min_flops = min_flops,
            device = device,
            initial_mean=initial_mean,
            initial_std=initial_std,
            slimming_type = slimming_type
            )
        initial_pop = pruning_problem.initial_population(algorithm.pop_size)
        pruning_problem.running = True
        g_best = algorithm.solve(problem=pruning_problem, starting_solutions=initial_pop)

        best_individuals = algorithm.history.list_current_best_fit
        if best_individuals[-1] > 0.:
            break

    champion = g_best.solution

    pruned_model = pruning_problem.get_pruned_model(champion)

    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    #pruned_acc = evaluate(pruned_model, testloader, device, verbose=False)
    #train(pruned_model, trainloader, testloader, criterion, optimizer, device, epochs=2)
    accuracy = evaluate(pruned_model, testloader, device, verbose=False)

    return {
            'best_individuals': best_individuals,
            'champion': champion.tolist(),
            'final_accuracy': accuracy,
            'solutions': [[[i.solution.tolist(), i.target.fitness] for i in a] for a in algorithm.history.list_population],
            'final_solutions': [a.solution.tolist() for a in algorithm.pop],
            'epoch_times': algorithm.history.list_epoch_time
            }

def generic_prune(algo, model, testloader, trainloader, device, generations, population_size, svd_amount=.75, prune_amount=.75, flop_amount=.75, loss_type='acc', layers=None, criterion=None, learning_rate=4e-4, initial_mean=.5, initial_std=.25, slimming_type = 'hybrid'):
    algorithm = algo(
            epoch=generations, pop_size=population_size,
            log_to='console'
            )
    return solve(
            model, testloader, trainloader, algorithm, device,
            layers = layers, multi_objective = False,
            loss_type = loss_type, min_svd = svd_amount,
            min_flops = flop_amount,
            min_prune = prune_amount, criterion = None,
            learning_rate = learning_rate,
            initial_mean = initial_mean, initial_std = initial_std,
            slimming_type = slimming_type
            )

genetic_prune = partial(generic_prune, mealpy.evolutionary_based.GA.BaseGA)
pso_prune = partial(generic_prune, mealpy.swarm_based.PSO.OriginalPSO)
aiwpso_prune = partial(generic_prune, mealpy.swarm_based.PSO.AIW_PSO)
cpso_prune = partial(generic_prune, mealpy.swarm_based.PSO.C_PSO)
ldwpso_prune = partial(generic_prune, mealpy.swarm_based.PSO.LDW_PSO)
clpso_prune = partial(generic_prune, mealpy.swarm_based.PSO.CL_PSO)
htvacpso_prune = partial(generic_prune, mealpy.swarm_based.PSO.HPSO_TVAC)
ppso_prune = partial(generic_prune, mealpy.swarm_based.PSO.P_PSO)

def random_search_prune(
        model, testloader, trainloader, device,
        generations, population_size,
        svd_amount=.75, prune_amount=.75, flop_amount=.75,
        loss_type='acc', layers=None, criterion=None,
        learning_rate=4e-4, initial_mean=.5, initial_std=.25,
        slimming_type = 'hybrid'
        ):
    budget = generations * population_size
    pruning_problem = PruningProblem(
        model, testloader,
        layer_classes=layers,
        multi_objective=False,
        loss_type=loss_type,
        min_svd=svd_amount,
        min_prune=prune_amount,
        min_flops=flop_amount,
        device=device,
        initial_mean=initial_mean,
        initial_std=initial_std,
        slimming_type = slimming_type
    )
    pruning_problem.running = True

    dim = pruning_problem.dim
    best_obj = -1
    best_sol = None
    history = []

    for _ in range(budget):
        sol = [random.random() for _ in range(dim)]
        obj_fn = pruning_problem.obj_func(sol)[0]
        #acc = evaluate_solution(pruning_problem, sol, testloader, device)
        history.append((sol, obj_fn))

        if obj_fn > best_obj:
            best_obj = obj_fn
            best_sol = sol
    best_acc = evaluate_solution(pruning_problem, best_sol, testloader, device)

    return {
        "method": "random_search",
        "champion": best_sol,
        "final_accuracy": best_acc,
        "history": history
    }

def grid_scan_prune(
    model, testloader, trainloader, device,
    generations, population_size,
    svd_amount=.75, prune_amount=.75, flop_amount=.75,
    loss_type='acc', layers=None, criterion=None,
    learning_rate=4e-4, initial_mean=.5, initial_std=.25,
    grid=tuple(i/10 for i in range(1, 10)),
    slimming_type = 'hybrid'
    ):
    pruning_problem = PruningProblem(
        model, testloader,
        layer_classes=layers,
        multi_objective=False,
        loss_type=loss_type,
        min_svd=svd_amount,
        min_prune=prune_amount,
        min_flops=flop_amount,
        device=device,
        initial_mean=initial_mean,
        initial_std=initial_std,
        slimming_type = slimming_type
    )
    pruning_problem.running = True

    dim = pruning_problem.dim
    len_mods = len(pruning_problem.target_modules)
    best_obj = -1
    best_sol = None
    history = []

    for v_prune in grid:
        for v_svd in grid:
            sol = [v_prune] * len_mods + [v_svd] * (dim - len_mods)
            obj_fn = pruning_problem.obj_func(sol)[0]
            #acc = evaluate_solution(pruning_problem, sol, testloader, device)
            history.append((v_prune, v_svd, obj_fn))

            if obj_fn > best_obj:
                best_obj = obj_fn
                best_sol = sol
    best_acc = evaluate_solution(pruning_problem, best_sol, testloader, device)
    print("Solution found...", file=sys.stderr)
    return {
        "method": "grid_scan",
        "champion": best_sol,
        "final_accuracy": best_acc,
        "grid_results": history
    }

def uniform_prune(
    model, testloader, trainloader, device,
    generations, population_size,
    svd_amount=.75, prune_amount=.75, flop_amount=.75,
    loss_type='acc', layers=None, criterion=None,
    learning_rate=4e-4, initial_mean=.5, initial_std=.25,
    grid=tuple(i/20 for i in range(1, 20)),
    slimming_type = 'hybrid'
):
    pruning_problem = PruningProblem(
        model, testloader,
        layer_classes=layers,
        multi_objective=False,
        loss_type=loss_type,
        min_svd=svd_amount,
        min_prune=prune_amount,
        min_flops=flop_amount,
        device=device,
        initial_mean=initial_mean,
        initial_std=initial_std,
        slimming_type = slimming_type
    )
    pruning_problem.running = True

    dim = pruning_problem.dim
    len_mods = len(pruning_problem.target_modules)
    solution = [prune_amount] * len_mods + [svd_amount] * (dim - len_mods)

    acc = evaluate_solution(pruning_problem, solution, testloader, device)

    return {
        "method": "uniform",
        "champion": solution,
        "final_accuracy": acc
    }

def monotone_prune(
    model, testloader, trainloader, device,
    generations, population_size,
    svd_amount=.75, prune_amount=.75, flop_amount=.75,
    loss_type='acc', layers=None, criterion=None,
    learning_rate=4e-4, initial_mean=.5, initial_std=.25,
    mode="back",   # "back" or "front"
    slimming_type = 'hybrid'
):
    """
    Deterministic monotone layer-wise schedule
    that EXACTLY satisfies min_prune and min_svd.
    """

    pruning_problem = PruningProblem(
        model, testloader,
        layer_classes=layers,
        multi_objective=False,
        loss_type=loss_type,
        min_svd=svd_amount,
        min_prune=prune_amount,
        min_flops=flop_amount,
        device=device,
        initial_mean=initial_mean,
        initial_std=initial_std,
        slimming_type = slimming_type
    )
    pruning_problem.running = True

    dim = pruning_problem.dim
    n_prune = len(pruning_problem.target_modules)
    n_svd = dim - n_prune

    def monotone_schedule(n, mode):
        if n == 0:
            return []

        t = np.linspace(1/n, 1, n)
        base = t if mode == "back" else (1 - t)

        # normalize to mean = 1
        base /= base.mean()

        return base

    # ---- PRUNING PART ----
    prune_base = monotone_schedule(n_prune, mode)
    prune_sol = (prune_amount * prune_base).tolist()

    # ---- SVD PART ----
    svd_base = monotone_schedule(n_svd, mode)
    svd_sol = (svd_amount * svd_base).tolist()

    solution = prune_sol + svd_sol

    # safety (numerical)
    solution = np.clip(solution, 0.05, 1.0).tolist()

    obj = pruning_problem.obj_func(solution)[0]
    acc = evaluate_solution(pruning_problem, solution, testloader, device)

    return {
        "method": f"monotone_{mode}",
        "champion": solution,
        "objective": obj,
        "final_accuracy": acc,
    }


def greedy_prune(
        model, testloader, trainloader, device,
        generations, population_size,
        svd_amount=.75, prune_amount=.75, flop_amount=.75,
        loss_type='acc', layers=None, criterion=None,
        learning_rate=4e-4,
        initial_mean=.5, initial_std=.25,
        step=0.1,
        clamp=(0.0, 1.0),
        restarts=1,
        slimming_type = 'hybrid'
        ):
    """
    Greedy coordinate ascent with identical evaluation budget
    as random_search_prune.
    """

    budget = generations * population_size

    pruning_problem = PruningProblem(
        model, testloader,
        layer_classes=layers,
        multi_objective=False,
        loss_type=loss_type,
        min_svd=svd_amount,
        min_prune=prune_amount,
        min_flops=flop_amount,
        device=device,
        initial_mean=initial_mean,
        initial_std=initial_std,
        slimming_type = slimming_type
    )
    pruning_problem.running = True

    dim = pruning_problem.dim
    history = []

    best_global_obj = -1
    best_global_sol = None

    def clip(x):
        return max(clamp[0], min(clamp[1], x))

    evals_used = 0

    for _ in range(restarts):

        # Initialize solution
        sol = np.random.normal(initial_mean, initial_std, dim)
        sol = np.clip(sol, *clamp).tolist()

        obj = pruning_problem.obj_func(sol)[0]
        history.append((sol.copy(), obj))
        evals_used += 1

        improved = True

        prog = tqdm.tqdm()

        while improved and evals_used < budget:
            improved = False

            for i in range(dim):
                if evals_used >= budget:
                    break

                current = sol[i]
                candidates = [
                    clip(current + step),
                    clip(current - step)
                ]

                for v in candidates:
                    if evals_used >= budget:
                        break

                    trial = sol.copy()
                    trial[i] = v

                    trial_obj = pruning_problem.obj_func(trial)[0]
                    history.append((trial.copy(), trial_obj))
                    evals_used += 1
                    prog.update(1)

                    if trial_obj > obj:
                        sol = trial
                        obj = trial_obj
                        improved = True
                        break  # greedy: accept first improvement

        if obj > best_global_obj:
            best_global_obj = obj
            best_global_sol = sol.copy()

        if evals_used >= budget:
            break

    best_acc = evaluate_solution(
        pruning_problem, best_global_sol, testloader, device
    )

    return {
        "method": "greedy_search",
        "champion": best_global_sol,
        "final_accuracy": best_acc,
        "history": history
    }

