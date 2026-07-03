import os
import numpy as np


import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parents[1] / "tests"))
from testdata import filter_detectors_by_basis, get_test_circuit

import sinter
import multiprocessing
from relay_bp.stim import sinter_decoders, SinterDecoder_RELAYBP_CPP
from relay_bp.stim.sinter.utils import write_stats
import argparse


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--taskid", "-tid", type=int, required=True)
    args = parser.parse_args()
    taskid = args.taskid

    basis = "Z"
    n = 144
    k = 12
    d = 12
    rounds = d

    num_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", multiprocessing.cpu_count()))

    basis = "Z"
    circuit_strs = [f"bicycle_bivariate_{n}_{k}_{d}_memory_{basis}"]

    error_rates = np.linspace(0.002, 0.005, 4)
    error_rate = error_rates[taskid]

    # Disable to rerun the data
    # Depending on the machine, this may take a few hours to run. Consider turning down the Relay values or the number of shots
    save_load = True

    # Note: These parameters were tuned for the gross ([[144,12,12]] code and
    # may yield different performance with different code parameters.
    # See the other notebooks in the repository for examples on how to tune these
    # values.


    gamma0=0.1
    pre_iter=80
    num_sets=300
    set_max_iter=60
    gamma_dist_interval=[-0.24, 0.66]
    stop_nconv=5

    decoder_params = dict(
        gamma0=gamma0,
        pre_iter=pre_iter,
        num_sets=num_sets,
        set_max_iter=set_max_iter,
        gamma_dist_interval=gamma_dist_interval,
        stop_nconv=stop_nconv,
    )

    decoders = sinter_decoders(
        **decoder_params
    )

    # relay bp cpp parameters
    maximum_legs = num_sets + 1 # +1 to include the initial uniform memories
    maximum_solutions = stop_nconv
    maximum_iterations_per_leg = [pre_iter] + [set_max_iter] * num_sets
    # memory_strengths_per_leg = np.concatenate([[[gamma0]*n], random_gammas(num_sets, n, gamma_dist_interval)])
    memory_strengths_per_leg = None
    auto_generate_memories = [gamma0, gamma_dist_interval]
    ibm_implementation = True

    del decoders["mem-bp"]
    del decoders["msl-bp"]
    del decoders["relay-bp-cpp"]
    decoders["relay-bp-cpp-ibm"] = SinterDecoder_RELAYBP_CPP(
            maximum_legs=maximum_legs,
            maximum_solutions=maximum_solutions,
            maximum_iterations_per_leg=maximum_iterations_per_leg,
            memory_strengths_per_leg=memory_strengths_per_leg,
            auto_generate_memories=auto_generate_memories,
            ibm_implementation=True,
    )
    decoders["relay-bp-cpp-qldpc"] = SinterDecoder_RELAYBP_CPP(
            maximum_legs=maximum_legs,
            maximum_solutions=maximum_solutions,
            maximum_iterations_per_leg=maximum_iterations_per_leg,
            memory_strengths_per_leg=memory_strengths_per_leg,
            auto_generate_memories=auto_generate_memories,
            ibm_implementation=False,
    )

    def select_num_shots(p, decoder):
        # if decoder != "relay-bp":
        #     return 500
        if p >= 0.005:
            return 500
        elif p < 0.005 and p >= 0.004:
            return 1_000
        elif p < 0.004 and p >= 0.003:
            return 5_000
        elif p < 0.003 and p >= 0.002:
            return 20_000
        return 100_000

    # def select_num_shots(p, decoder):
    #     return 1000

    def generate_sinter_tasks():
        for circuit_str in circuit_strs:
            circuit = get_test_circuit(circuit=circuit_str, distance=d, rounds=rounds, error_rate=error_rate,)
            for XYZ in [True, False]:
                if not XYZ:
                    circuit = filter_detectors_by_basis(circuit, basis)
                dem = circuit.detector_error_model()
                for decoder in decoders.keys():
                    yield sinter.Task(
                        circuit=circuit,
                        detector_error_model=dem,
                        decoder=decoder,
                        json_metadata={
                            "circuit": circuit_str,
                            "p": error_rate,
                            "n": n,
                            "k": k,
                            "d": d,
                            "r": rounds,
                            "xyz": XYZ,
                            "decoder_params": decoder_params,
                        },
                        collection_options=sinter.CollectionOptions(max_shots=select_num_shots(error_rate, decoder))
                    )

    # Collect the samples (takes a few minutes).
    save_file = str(Path(__file__).parent / f"data/consistency_check_task{taskid}.csv") if save_load else None
    samples = sinter.collect(
            tasks=generate_sinter_tasks(),
            num_workers=num_workers,
            custom_decoders=decoders,
            print_progress=True,
            save_resume_filepath=save_file,
       )

    if save_load:
        # Save consolidated samples rather than each job for disksize reasons
        write_stats(samples, save_file)
