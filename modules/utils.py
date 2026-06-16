#!/usr/bin/env python3
import os
import subprocess
from tqdm import tqdm
from typing import List, Callable, Iterable
import multiprocessing

def run_command(cmd, log_path, cpus=1):
    """
    Run an external command and log its output to a file.
    Args:
        cmd (list): The command to run as a list of arguments.
        log_path (str): The path to the log file where output will be written.
        cpus (int): The number of CPUs to use for the command.
    Raises:
        RuntimeError: If the command returns a non-zero exit code.
    """
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": str(cpus),
        "OPENBLAS_NUM_THREADS": str(cpus),
        "MKL_NUM_THREADS": str(cpus),
        "NUMEXPR_NUM_THREADS": str(cpus),
        "VECLIB_MAXIMUM_THREADS": str(cpus),
        "BLIS_NUM_THREADS": str(cpus),
    })
    with open(log_path, "w") as log:
        process = subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            env=env
        )
    if process.returncode != 0:
        raise RuntimeError(f"External command failed (see {log_path})")


def run_in_parallel(function: Callable, args_list: Iterable[List], cpus: int) -> List:
    """
    Run a given function in parallel over available CPUs.
    Args:
        function (Callable): The function to call.
        args_list (Iterable[List]): Iterable of argument lists for each function call.
        cpus (int): Number of CPUs to use.
    Returns:
        List: List of return values from each function call.
    """
    if cpus <= 1:
        results = []
        for args in tqdm(args_list, desc="Processing"):
            results.append(function(*args))
        return results
    for item in args_list:
        try:
            iter(item)
        except TypeError:
            raise TypeError(f"Each element of args_list must be an iterable of arguments. Got: {item}")
    manager = multiprocessing.Manager()
    results = manager.list()
    pbar = tqdm(total=len(args_list), desc="Processing")
    def callback(result):
        results.append(result)
        pbar.update()
    with multiprocessing.Pool(cpus) as pool:
        for args in args_list:
            pool.apply_async(function, args=args, callback=callback)
        pool.close()
        pool.join()
    pbar.close()
    return list(results)

def run_in_parallel_v2(function: Callable, args_list: List, cpus: int) -> List:
    '''
    Run a given function in parallel over available CPUs.
    Args:
        function (Callable): The function to call.
        args_list (List): List of argument tuples for each function call.
        cpus (int): Number of CPUs to use.
    Returns:
        List: List of return values from each function call.
    '''
    if cpus <= 1:
        return [function(*args) for args in args_list]

    with multiprocessing.Pool(cpus) as pool:
        return pool.starmap(function, args_list)