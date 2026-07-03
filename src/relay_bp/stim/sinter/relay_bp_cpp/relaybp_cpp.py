from pickletools import uint8

import numpy as np
from scipy.sparse import csc_matrix
from ldpc.relay_bp_decoder import RelayBpDecoder
import stim
from typing import List, FrozenSet, Dict, Tuple
from dataclasses import dataclass
from relay_bp.stim.sinter import CheckMatrices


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

def iter_set_xor(set_list: List[List[int]]) -> FrozenSet[int]:
    out = set()
    for x in set_list:
        s = set(x)
        out = (out - s) | (s - out)
    return frozenset(out)


def dict_to_csc_matrix(
    elements_dict: Dict[int, FrozenSet[int]], shape: Tuple[int, int]
) -> csc_matrix:
    """
    Constructs a `scipy.sparse.csc_matrix` check matrix from a dictionary `elements_dict` giving the indices of nonzero
    rows in each column.

    Parameters
    ----------
    elements_dict : dict[int, frozenset[int]]
        A dictionary giving the indices of nonzero rows in each column. `elements_dict[i]` is a frozenset of ints
        giving the indices of nonzero rows in column `i`.
    shape : Tuple[int, int]
        The dimensions of the matrix to be returned

    Returns
    -------
    scipy.sparse.csc_matrix
        The `scipy.sparse.csc_matrix` check matrix defined by `elements_dict` and `shape`
    """
    nnz = sum(len(v) for k, v in elements_dict.items())
    data = np.ones(nnz, dtype=np.uint8)
    row_ind = np.zeros(nnz, dtype=np.int64)
    col_ind = np.zeros(nnz, dtype=np.int64)
    i = 0
    for col, v in elements_dict.items():
        for row in v:
            row_ind[i] = row
            col_ind[i] = col
            i += 1
    return csc_matrix((data, (row_ind, col_ind)), shape=shape)


@dataclass
class DemMatrices:
    check_matrix: csc_matrix
    observables_matrix: csc_matrix
    edge_check_matrix: csc_matrix
    edge_observables_matrix: csc_matrix
    hyperedge_to_edge_matrix: csc_matrix
    priors: np.ndarray

def detector_error_model_to_check_matrices(
    dem: stim.DetectorErrorModel, allow_undecomposed_hyperedges: bool = True
) -> DemMatrices:
    """
    THIS PRODUCES AN EQUIVALENT TO CHECKMATRICES

    Convert a `stim.DetectorErrorModel` into a `DemMatrices` object.

    Parameters
    ----------
    dem : stim.DetectorErrorModel
        A stim DetectorErrorModel
    allow_undecomposed_hyperedges: bool
        If True, don't raise an exception if a hyperedge is not decomposable. Instead, the hyperedge `h` is still added
        to the `DemMatrices.check_matrix`, `DemMatrices.observables_matrix` and `DemMatrices.priors` but it will not
        have any edges in its decomposition in `DemMatrices.hyperedge_to_edge_matrix[:, h]`.
    Returns
    -------
    DemMatrices
        A collection of matrices representing the stim DetectorErrorModel
    """
    hyperedge_ids: Dict[FrozenSet[int], int] = {}
    edge_ids: Dict[FrozenSet[int], int] = {}
    hyperedge_obs_map: Dict[int, FrozenSet[int]] = {}
    edge_obs_map: Dict[int, FrozenSet[int]] = {}
    priors_dict: Dict[int, float] = {}
    hyperedge_to_edge: Dict[int, FrozenSet[int]] = {}

    def handle_error(
        prob: float, detectors: List[List[int]], observables: List[List[int]]
    ) -> None:
        hyperedge_dets = iter_set_xor(detectors)
        hyperedge_obs = iter_set_xor(observables)

        if hyperedge_dets not in hyperedge_ids:
            hyperedge_ids[hyperedge_dets] = len(hyperedge_ids)
            priors_dict[hyperedge_ids[hyperedge_dets]] = 0.0
        hid = hyperedge_ids[hyperedge_dets]
        hyperedge_obs_map[hid] = hyperedge_obs
        priors_dict[hid] = priors_dict[hid] * (1 - prob) + prob * (1 - priors_dict[hid])

        eids = []
        for i in range(len(detectors)):
            e_dets = frozenset(detectors[i])
            e_obs = frozenset(observables[i])

            if len(e_dets) > 2:
                if not allow_undecomposed_hyperedges:
                    raise ValueError(
                        "A hyperedge error mechanism was found that was not decomposed into edges. "
                        "This can happen if you do not set `decompose_errors=True` as required when "
                        "calling `circuit.detector_error_model`."
                    )
                else:
                    continue

            if e_dets not in edge_ids:
                edge_ids[e_dets] = len(edge_ids)
            eid = edge_ids[e_dets]
            eids.append(eid)
            edge_obs_map[eid] = e_obs

        if hid not in hyperedge_to_edge:
            hyperedge_to_edge[hid] = frozenset(eids)

    for instruction in dem.flattened():
        if instruction.type == "error":
            dets: List[List[int]] = [[]]
            frames: List[List[int]] = [[]]
            t: stim.DemTarget
            p = instruction.args_copy()[0]
            for t in instruction.targets_copy():
                if t.is_relative_detector_id():
                    dets[-1].append(t.val)
                elif t.is_logical_observable_id():
                    frames[-1].append(t.val)
                elif t.is_separator():
                    dets.append([])
                    frames.append([])
            handle_error(p, dets, frames)
        elif instruction.type == "detector":
            pass
        elif instruction.type == "logical_observable":
            pass
        else:
            raise NotImplementedError()
    check_matrix = dict_to_csc_matrix(
        {v: k for k, v in hyperedge_ids.items()},
        shape=(dem.num_detectors, len(hyperedge_ids)),
    )
    observables_matrix = dict_to_csc_matrix(
        hyperedge_obs_map, shape=(dem.num_observables, len(hyperedge_ids))
    )
    priors = np.zeros(len(hyperedge_ids))
    for i, p in priors_dict.items():
        priors[i] = p
    hyperedge_to_edge_matrix = dict_to_csc_matrix(
        hyperedge_to_edge, shape=(len(edge_ids), len(hyperedge_ids))
    )
    edge_check_matrix = dict_to_csc_matrix(
        {v: k for k, v in edge_ids.items()}, shape=(dem.num_detectors, len(edge_ids))
    )
    edge_observables_matrix = dict_to_csc_matrix(
        edge_obs_map, shape=(dem.num_observables, len(edge_ids))
    )
    return DemMatrices(
        check_matrix=check_matrix,
        observables_matrix=observables_matrix,
        edge_check_matrix=edge_check_matrix,
        edge_observables_matrix=edge_observables_matrix,
        hyperedge_to_edge_matrix=hyperedge_to_edge_matrix,
        priors=priors,
    )


def random_gammas(legs, bit_count, gamma_dist_interval):
    """ Generate explicit random gammas for seeding relay bp """
    scale = gamma_dist_interval[1] - gamma_dist_interval[0]
    return np.random.rand(legs, bit_count) * scale + gamma_dist_interval[0]


def create_decoder(pcm: csc_matrix, priors: np.ndarray, **kwargs) -> RelayBpDecoder:
    auto_generate_memories = kwargs.get("auto_generate_memories", None)
    if "auto_generate_memories" in kwargs.keys(): del kwargs["auto_generate_memories"]

    memory_strengths_per_leg = kwargs.get("memory_strengths_per_leg", None)
    maximum_legs = kwargs.get("maximum_legs", 1)
    bit_count = pcm.shape[1]

    if auto_generate_memories is not None:
        if maximum_legs > 1:
            gammas = random_gammas(maximum_legs - 1, bit_count, auto_generate_memories[1])
            memory_strengths_per_leg = np.concatenate([[[auto_generate_memories[0]] * bit_count], gammas])
        else:
            memory_strengths_per_leg = np.array([[auto_generate_memories[0]] * bit_count])
    elif memory_strengths_per_leg is None:
        memory_strengths_per_leg = np.zeros((maximum_legs, bit_count))
    kwargs["memory_strengths_per_leg"] = memory_strengths_per_leg

    if kwargs.get("maximum_iterations_per_leg", None) is None:
        kwargs["maximum_iterations_per_leg"] = np.array([50] * maximum_legs)

    return RelayBpDecoder(pcm=pcm, error_channel=list(priors), **kwargs)


class RELAYBP_CPP:
    def __init__(
            self,
            model: stim.DetectorErrorModel,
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
        """Class for decoding stim circuits using relay belief propagation (BP).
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
        self._matrices = CheckMatrices.from_dem(model,
                                                decomposed_hyperedges=None,
                                                prune_decided_errors=True,
                                                threshold=0.0)
        # Check Hasan's dem to pcm is same as ibm dem to pcm
        # test = detector_error_model_to_check_matrices(
        #     model, allow_undecomposed_hyperedges=True
        # )
        # print((test.check_matrix != self._matrices.check_matrix).nnz, (test.observables_matrix != self._matrices.observables_matrix).nnz, (test.priors == self._matrices.error_priors).all())
        self.num_detectors = model.num_detectors
        self.num_errors = model.num_errors
        ms_scaling_factor = bp_kwargs.pop("ms_scaling_factor", ms_scaling_factor)
        self._relaybp = create_decoder(
            pcm=self._matrices.check_matrix,
            maximum_legs=maximum_legs,
            maximum_solutions=maximum_solutions,
            maximum_iterations_per_leg=maximum_iterations_per_leg,
            memory_strengths_per_leg=memory_strengths_per_leg,
            auto_generate_memories=auto_generate_memories,
            ibm_implementation=ibm_implementation,
            max_iter=max_bp_iters,
            bp_method=bp_method,
            schedule=schedule,
            ms_scaling_factor=ms_scaling_factor,
            priors=self._matrices.error_priors,
            input_vector_type="syndrome",
            **bp_kwargs,
        )

    def decode(self, syndrome: np.ndarray) -> np.ndarray:
        """
        Decode the syndrome and return a prediction of which observables were flipped.

        Parameters
        ----------
        syndrome : np.ndarray
            A single shot of syndrome data. This should be a binary array with a length equal to the
            number of detectors in the `stim.Circuit` or `stim.DetectorErrorModel`.

        Returns
        -------
        np.ndarray
            A binary numpy array `predictions` which predicts which observables were flipped.
        """
        corr = self._relaybp.decode(syndrome)
        return (self._matrices.observables_matrix @ corr) % 2

    def decode_batch(
            self,
            shots: np.ndarray,
            *,
            bit_packed_shots: bool = False,
            bit_packed_predictions: bool = False,
    ) -> np.ndarray:
        """
        Decode a batch of syndrome shots. Equivalent to iterating over each shot and calling `BP.decode`.

        Parameters
        ----------
        shots : np.ndarray
            A binary array with shape `(num_shots, num_detectors)`.

        Returns
        -------
        np.ndarray
            A 2D numpy array of dtype bool containing predicted observable flips.
        """
        if bit_packed_shots:
            shots = np.unpackbits(shots, axis=1, bitorder="little")[
                :, : self.num_detectors
            ]
        predictions = np.zeros(
            (shots.shape[0], self._matrices.observables_matrix.shape[0]), dtype=bool
        )
        for i in range(shots.shape[0]):
            predictions[i, :] = self.decode(shots[i, :])
        if bit_packed_predictions:
            predictions = np.packbits(predictions, axis=1, bitorder="little")
        return predictions
