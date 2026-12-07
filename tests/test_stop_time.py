#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright (C) 2026 Modelon AB
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 3 of the License.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.

from pathlib import Path

import pytest

from pyfmi.fmi2 import FMUModelME2, FMUModelCS2
from pyfmi.fmi3 import FMUModelME3, FMUModelCS3
from pyfmi.exceptions import FMUException

REFERENCE_FMU_PATH = Path(__file__).parent / 'files' / 'reference_fmus'
REFERENCE_FMU_PATHS = {
    FMUModelME2: REFERENCE_FMU_PATH / '2.0',
    FMUModelCS2: REFERENCE_FMU_PATH / '2.0',
    FMUModelME3: REFERENCE_FMU_PATH / '3.0',
    FMUModelCS3: REFERENCE_FMU_PATH / '3.0',
}

class DoStepRecorder:
    """Records the arguments of each do_step call."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.do_steps = []

    def do_step(self, current_t, step_size, new_step = True):
        self.do_steps.append((current_t, step_size))
        return super().do_step(current_t, step_size, new_step)

class Fmi2ExperimentRecorder:
    """Records stop_time_defined and stop_time as passed to an FMI 2 FMU at initialization."""
    def setup_experiment(self, tolerance_defined = True, tolerance = "Default", start_time = "Default",
                         stop_time_defined = False, stop_time = "Default"):
        self.experiment = (stop_time_defined, stop_time)
        super().setup_experiment(tolerance_defined, tolerance, start_time, stop_time_defined, stop_time)

class Fmi3ExperimentRecorder:
    """Records stop_time_defined and stop_time as passed to an FMI 3 FMU at initialization."""
    def enter_initialization_mode(self, tolerance_defined = True, tolerance = "Default", start_time = "Default",
                                  stop_time_defined = False, stop_time = "Default"):
        self.experiment = (stop_time_defined, stop_time)
        super().enter_initialization_mode(tolerance_defined, tolerance, start_time, stop_time_defined, stop_time)

EXPERIMENT_RECORDERS = {FMUModelME2: Fmi2ExperimentRecorder, FMUModelME3: Fmi3ExperimentRecorder}

def load_model(model_class, fmu, *recorders):
    """Loads a reference FMU as model_class, with the given recorders mixed in."""
    recording_class = type(model_class.__name__, (*recorders, model_class), {})
    return recording_class(REFERENCE_FMU_PATHS[model_class] / fmu)

def load_model_recording_time(model_class, fmu):
    """Loads a reference FMU as model_class, recording the largest time set on it."""
    def set_time(self, t):
        if t is not None:
            self.largest_time_set = max(self.largest_time_set, t)
        model_class.time.__set__(self, t)
    time_property = property(lambda self: model_class.time.__get__(self), set_time)
    recording_class = type(model_class.__name__, (model_class,),
                           {"time": time_property, "largest_time_set": float("-inf")})
    return recording_class(REFERENCE_FMU_PATHS[model_class] / fmu)

def initialize_with_defined_stop_time(model, stop_time):
    """Initializes a Co-Simulation model by hand, with a defined stop time."""
    if isinstance(model, FMUModelCS2):
        model.setup_experiment(stop_time_defined = True, stop_time = stop_time)
        model.initialize()
    else:
        model.initialize(stop_time_defined = True, stop_time = stop_time)

@pytest.fixture(params = [FMUModelCS2, FMUModelCS3], ids = ["cs2", "cs3"])
def cs_model_class(request):
    return request.param

@pytest.fixture(params = [FMUModelME2, FMUModelME3], ids = ["me2", "me3"])
def me_model_class(request):
    return request.param

@pytest.fixture(params = [FMUModelME2, FMUModelCS2, FMUModelME3, FMUModelCS3], ids = ["me2", "cs2", "me3", "cs3"])
def model_class(request):
    return request.param

class TestCoSimulationGrid:
    # With these, the last grid point plus the constant step size is not the final time.
    @pytest.mark.parametrize("final_time, ncp", [(100.0, 500), (3.0, 100)])
    def test_last_step_ends_at_final_time(self, cs_model_class, final_time, ncp):
        """Test that the last do_step ends exactly at the final time."""
        # Given
        model = load_model(cs_model_class, "Dahlquist.fmu", DoStepRecorder)

        # When
        model.simulate(0.0, final_time, options = {"ncp": ncp})

        # Then
        last_t, last_h = model.do_steps[-1]
        assert last_t + last_h == final_time

    @pytest.mark.parametrize("final_time, ncp", [(100.0, 500), (3.0, 100)])
    def test_result_ends_at_final_time(self, cs_model_class, final_time, ncp):
        """Test that the last result point is at exactly the final time."""
        # Given
        model = load_model(cs_model_class, "Dahlquist.fmu")

        # When
        res = model.simulate(0.0, final_time, options = {"ncp": ncp})

        # Then
        assert res["time"][-1] == final_time

    def test_zero_length_run_takes_no_step(self, cs_model_class):
        """Test that a run with final time equal to start time calls no do_step."""
        # Given
        model = load_model(cs_model_class, "Dahlquist.fmu", DoStepRecorder)

        # When
        model.simulate(1.0, 1.0)

        # Then
        assert model.do_steps == []

    def test_zero_length_run_stores_initial_values(self, cs_model_class):
        """Test that a run with final time equal to start time stores the initialized values."""
        # Given
        model = load_model(cs_model_class, "Dahlquist.fmu")
        initial_x = 1.0 # start value of x in Dahlquist

        # When
        res = model.simulate(1.0, 1.0)

        # Then
        assert list(res["time"]) == [1.0]
        assert list(res["x"]) == [initial_x]

@pytest.mark.assimulo
class TestModelExchangeStopTimeDefined:
    def test_stop_time_not_defined_by_default(self, me_model_class):
        """Test that by default the FMU is not told that the run stops at the final time."""
        # Given
        model = load_model(me_model_class, "Dahlquist.fmu", EXPERIMENT_RECORDERS[me_model_class])

        # When
        model.simulate(0.0, 3.3)

        # Then
        assert model.experiment == (False, 3.3)

    def test_option_defines_final_time_as_stop_time(self, me_model_class):
        """Test that the option tells the FMU that the run stops at the final time."""
        # Given
        model = load_model(me_model_class, "Dahlquist.fmu", EXPERIMENT_RECORDERS[me_model_class])

        # When
        model.simulate(0.0, 3.3, options = {"stop_time_defined": True})

        # Then
        assert model.experiment == (True, 3.3)

    @pytest.mark.parametrize("solver", ["CVode", "Radau5ODE", "RungeKutta34", "Dopri5", "RodasODE", "LSODAR", "ExplicitEuler", "ImplicitEuler"])
    @pytest.mark.parametrize("ncp", [500, 0])
    def test_no_time_past_final_time_is_set(self, me_model_class, solver, ncp):
        """Test that the model is never evaluated past a defined stop time."""
        # Given
        model = load_model_recording_time(me_model_class, "VanDerPol.fmu")
        final_time = 3.3

        # When
        model.simulate(0.0, final_time, options = {"solver": solver, "ncp": ncp, "stop_time_defined": True})

        # Then
        assert model.largest_time_set == final_time

class TestContinuationRun:
    def test_continuation_past_defined_stop_time_raises(self, model_class):
        """Test that a continuation run past the stop time of the first run raises."""
        # Given
        model = load_model(model_class, "Dahlquist.fmu")
        model.simulate(0.0, 1.0, options = {"stop_time_defined": True})

        # When, Then
        with pytest.raises(FMUException, match = "past the stop time 1.0"):
            model.simulate(1.0, 2.0, options = {"initialize": False})

    def test_continuation_past_final_time_works_by_default(self, model_class):
        """Test that without a defined stop time a continuation run can go past the first final time."""
        # Given
        model = load_model(model_class, "Dahlquist.fmu")
        model.simulate(0.0, 1.0)

        # When
        res = model.simulate(1.0, 2.0, options = {"initialize": False})

        # Then
        assert res["time"][-1] == 2.0

    def test_continuation_up_to_stop_time_defined_by_hand_works(self, cs_model_class):
        """Test that continuation runs up to a stop time defined at manual initialization work."""
        # Given
        model = load_model(cs_model_class, "Dahlquist.fmu")
        initialize_with_defined_stop_time(model, stop_time = 2.0)
        model.simulate(0.0, 1.0, options = {"initialize": False})

        # When
        res = model.simulate(1.0, 2.0, options = {"initialize": False})

        # Then
        assert res["time"][-1] == 2.0

    def test_continuation_past_stop_time_defined_by_hand_raises(self, cs_model_class):
        """Test that a continuation run past a stop time defined at manual initialization raises."""
        # Given
        model = load_model(cs_model_class, "Dahlquist.fmu")
        initialize_with_defined_stop_time(model, stop_time = 2.0)
        model.simulate(0.0, 1.0, options = {"initialize": False})

        # When, Then
        with pytest.raises(FMUException, match = "past the stop time 2.0"):
            model.simulate(1.0, 3.0, options = {"initialize": False})

    def test_reset_clears_defined_stop_time(self, model_class):
        """Test that after a reset, a new run is not bound by the stop time of the previous one."""
        # Given
        model = load_model(model_class, "Dahlquist.fmu")
        model.simulate(0.0, 1.0, options = {"stop_time_defined": True})
        model.reset()

        # When
        res = model.simulate(0.0, 2.0)

        # Then
        assert res["time"][-1] == 2.0
