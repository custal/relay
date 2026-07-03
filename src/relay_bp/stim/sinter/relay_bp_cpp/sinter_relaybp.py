import pathlib

from sinter import Decoder, CompiledDecoder
import numpy as np

import stim

from .relaybp_cpp import RELAYBP_CPP
from .config import (
    DEFAULT_RELAYBP_MAX_LEGS,
    DEFAULT_RELAYBP_MAX_SOLS,
    DEFAULT_RELAYBP_MAX_ITERS_PER_LEG,
    DEFAULT_RELAYBP_MEM_STREN_PER_LEG,
    DEFAULT_RELAYBP_IBM_IMP,
    DEFAULT_RELAYBP_MAX_BP_ITERS,
    DEFAULT_RELAYBP_BP_METHOD,
    DEFAULT_RELAYBP_MS_SCALING_FACTOR,
    DEFAULT_RELAYBP_AUTO_GEN_MEMS,
    DEFAULT_RELAYBP_SCHEDULE,
)


class SinterCompiledDecoder_RELAYBP_CPP(CompiledDecoder):
    def __init__(self, decoder: "RELAYBP_CPP"):
        self.decoder = decoder

    def decode_shots_bit_packed(
        self,
        *,
        bit_packed_detection_event_data: "np.ndarray",
    ) -> "np.ndarray":
        return self.decoder.decode_batch(
            shots=bit_packed_detection_event_data,
            bit_packed_shots=True,
            bit_packed_predictions=True,
        )


class SinterDecoder_RELAYBP_CPP(Decoder):
    def __init__(
        self,
        maximum_legs=DEFAULT_RELAYBP_MAX_LEGS,
        maximum_solutions=DEFAULT_RELAYBP_MAX_SOLS,
        maximum_iterations_per_leg=DEFAULT_RELAYBP_MAX_ITERS_PER_LEG,
        memory_strengths_per_leg=DEFAULT_RELAYBP_MEM_STREN_PER_LEG,
        auto_generate_memories=DEFAULT_RELAYBP_AUTO_GEN_MEMS,
        ibm_implementation=DEFAULT_RELAYBP_IBM_IMP,
        max_bp_iters: int = DEFAULT_RELAYBP_MAX_BP_ITERS,
        bp_method: str = DEFAULT_RELAYBP_BP_METHOD,
        ms_scaling_factor: float = DEFAULT_RELAYBP_MS_SCALING_FACTOR,
        schedule: str = DEFAULT_RELAYBP_SCHEDULE,
        **bp_kwargs,
    ):
        """Class for decoding stim circuits with sinter using relay belief propagation (RELAYBP).
        This class uses an extension Joschka Roffe's BP decoder which implements IBMs relay BP decoder as a subroutine.
        For more information on the options and implementation of the BP subroutine, see the documentation of the LDPC
        library: https://roffe.eu/software/ldpc/index.html.
        Additional keyword arguments are passed to the ``BpDecoder`` class of the ldpc Python package.

        Parameters
        ----------
        model : stim.DetectorErrorModel
            The detector error model of the stim circuit to be decoded.
        maximum_legs: Optional[int] optional,
            The maximum number of legs to run. Will finish early if maximum number of solutions is found.
        maximum_solutions: Optional[int] optional,
            The maximum number of solutions to find. The simulation will finish early if this number of solutions is found.
        maximum_iterations_per_leg: Optional[np.ndarray] optional,
            The maximum number of iteration to perform for each leg. This must be a list of integers of the same length as 'maximum_legs'
        memory_strengths_per_leg: Optional[np.array] optional,
            The memory strengths to use on each leg. This must be a list of length 'maximum_legs' where each element is a
            list of floats representing the memory on each qubit for that leg.
        auto_generate_memories Option[list],
            If this is supplied then 'override memory_strengths_per_leg'.
            This argument should be of the form [initial_memory_strength, [random_memory_start, random_memeory_end]]
            where initial_memory_strength is the uniform memory strength of the first leg and
            [random_memory_start, random_memeory_end] is the interval from which to sample the memory strengths for all
            remaining legs.
        max_bp_iters : int, optional
            This attribute is DEPRECATED
            The maximum number of iterations of belief propagation.
        bp_method : str, optional
            The BP method. Currently implemented: 1) "product_sum"; 2) "min_sum".
        """
        self.maximum_legs = maximum_legs
        self.maximum_solutions = maximum_solutions
        self.maximum_iterations_per_leg = maximum_iterations_per_leg
        self.memory_strengths_per_leg = memory_strengths_per_leg
        self.auto_generate_memories = auto_generate_memories
        self.ibm_implementation = ibm_implementation
        self.max_bp_iters = max_bp_iters
        self.bp_method = bp_method
        self.ms_scaling_factor = ms_scaling_factor
        self.schedule = schedule
        self.bp_kwargs = bp_kwargs

    def compile_decoder_for_dem(
        self, *, dem: stim.DetectorErrorModel
    ) -> CompiledDecoder:
        bp = RELAYBP_CPP(
            maximum_legs=self.maximum_legs,
            maximum_solutions=self.maximum_solutions,
            maximum_iterations_per_leg=self.maximum_iterations_per_leg,
            memory_strengths_per_leg=self.memory_strengths_per_leg,
            auto_generate_memories=self.auto_generate_memories,
            ibm_implementation=self.ibm_implementation,
            model=dem,
            max_bp_iters=self.max_bp_iters,
            bp_method=self.bp_method,
            ms_scaling_factor=self.ms_scaling_factor,
            schedule=self.schedule,
            **self.bp_kwargs,
        )
        return SinterCompiledDecoder_RELAYBP_CPP(bp)

    def decode_via_files(
        self,
        *,
        num_shots: int,
        num_dets: int,
        num_obs: int,
        dem_path: pathlib.Path,
        dets_b8_in_path: pathlib.Path,
        obs_predictions_b8_out_path: pathlib.Path,
        tmp_dir: pathlib.Path,
    ) -> None:
        """Performs decoding by reading problems from, and writing solutions to, file paths.
        Args:
            num_shots: The number of times the circuit was sampled. The number of problems
                to be solved.
            num_dets: The number of detectors in the circuit. The number of detection event
                bits in each shot.
            num_obs: The number of observables in the circuit. The number of predicted bits
                in each shot.
            dem_path: The file path where the detector error model should be read from,
                e.g. using `stim.DetectorErrorModel.from_file`. The error mechanisms
                specified by the detector error model should be used to configure the
                decoder.
            dets_b8_in_path: The file path that detection event data should be read from.
                Note that the file may be a named pipe instead of a fixed size object.
                The detection events will be in b8 format (see
                https://github.com/quantumlib/Stim/blob/main/doc/result_formats.md ). The
                number of detection events per shot is available via the `num_dets`
                argument or via the detector error model at `dem_path`.
            obs_predictions_b8_out_path: The file path that decoder predictions must be
                written to. The predictions must be written in b8 format (see
                https://github.com/quantumlib/Stim/blob/main/doc/result_formats.md ). The
                number of observables per shot is available via the `num_obs` argument or
                via the detector error model at `dem_path`.
            tmp_dir: Any temporary files generated by the decoder during its operation MUST
                be put into this directory. The reason for this requirement is because
                sinter is allowed to kill the decoding process without warning, without
                giving it time to clean up any temporary objects. All cleanup should be done
                via sinter deleting this directory after killing the decoder.
        """
        dem = stim.DetectorErrorModel.from_file(dem_path)
        relaybp = RELAYBP_CPP(
            maximum_legs=self.maximum_legs,
            maximum_solutions=self.maximum_solutions,
            maximum_iterations_per_leg=self.maximum_iterations_per_leg,
            memory_strengths_per_leg=self.memory_strengths_per_leg,
            auto_generate_memories=self.auto_generate_memories,
            ibm_implementation=self.ibm_implementation,
            model=dem,
            max_bp_iters=self.max_bp_iters,
            bp_method=self.bp_method,
            ms_scaling_factor=self.ms_scaling_factor,
            schedule=self.schedule,
            **self.bp_kwargs,
        )
        shots = stim.read_shot_data_file(
            path=dets_b8_in_path,
            format="b8",
            num_detectors=dem.num_detectors,
            bit_packed=False,
        )
        predictions = relaybp.decode_batch(shots)
        stim.write_shot_data_file(
            data=predictions,
            path=obs_predictions_b8_out_path,
            format="b8",
            num_observables=dem.num_observables,
        )
