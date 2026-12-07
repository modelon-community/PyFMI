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
import gc

import pytest

from pyfmi.fmi2 import FMUModelME2, FMUModelCS2, FMI2_TERMINATED, FMI2_LAST_SUCCESSFUL_TIME
from pyfmi.fmi3 import FMUModelME3, FMUModelCS3
from pyfmi.fmi1 import FMI_DISCARD, FMI_WARNING
from pyfmi.exceptions import FMUException
from pyfmi import load_fmu

REFERENCE_FMU_PATH = Path(__file__).parent / 'files' / 'reference_fmus'
REFERENCE_FMU_PATHS = {
    FMUModelME2: REFERENCE_FMU_PATH / '2.0',
    FMUModelCS2: REFERENCE_FMU_PATH / '2.0',
    FMUModelME3: REFERENCE_FMU_PATH / '3.0',
    FMUModelCS3: REFERENCE_FMU_PATH / '3.0',
}

TERMINATE_AFTER = 0.5
STAIR_TERMINATE_TIME = 9.0 # Stair asks to terminate in the event at t = 9
STAIR_FINAL_COUNTER = 10

class TerminateInCompletedStep:
    """Asks to terminate in the first CompletedIntegratorStep at or after TERMINATE_AFTER."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.terminate_time = None
        self.event_mode_entered_at = []

    def completed_integrator_step(self, *args, **kwargs):
        enter_event_mode, terminate_simulation = super().completed_integrator_step(*args, **kwargs)
        if self.time >= TERMINATE_AFTER and self.terminate_time is None:
            self.terminate_time = self.time
            terminate_simulation = True
        return enter_event_mode, terminate_simulation

    def enter_event_mode(self):
        self.event_mode_entered_at.append(self.time)
        super().enter_event_mode()

DISCARD_TIME = 0.55 # inside the step from 0.5 to 0.6 with ncp = 10 on [0, 1]

class DiscardStep:
    """Discards the communication step that contains DISCARD_TIME, after computing up to it."""
    terminated = True

    def do_step(self, current_t, step_size, new_step = True):
        if current_t < DISCARD_TIME < current_t + step_size:
            super().do_step(current_t, DISCARD_TIME - current_t, new_step)
            return FMI_DISCARD
        return super().do_step(current_t, step_size, new_step)

    def get_real_status(self, status_kind):
        if status_kind == FMI2_LAST_SUCCESSFUL_TIME:
            return DISCARD_TIME
        return super().get_real_status(status_kind)

    def get_boolean_status(self, status_kind):
        if status_kind == FMI2_TERMINATED:
            return self.terminated
        return super().get_boolean_status(status_kind)

class DiscardStepWithoutTerminating(DiscardStep):
    """Discards the communication step that contains DISCARD_TIME and does not terminate."""
    terminated = False

class TerminateRecorder:
    """Counts the calls of terminate()."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.terminate_calls = 0

    def terminate(self):
        self.terminate_calls += 1
        super().terminate()

def load_model(model_class, fmu, *behaviours):
    """Loads a reference FMU as model_class, with the given behaviours mixed in."""
    model_class_with_behaviours = type(model_class.__name__, (*behaviours, model_class), {})
    return model_class_with_behaviours(REFERENCE_FMU_PATHS[model_class] / fmu)

@pytest.fixture(params = [FMUModelME2, FMUModelME3], ids = ["me2", "me3"])
def me_model_class(request):
    return request.param

@pytest.mark.assimulo
class TestModelExchangeTerminateSimulation:
    @pytest.mark.parametrize("ncp", [0, 500])
    def test_terminate_in_completed_step_ends_result_there(self, me_model_class, ncp):
        """Test that terminateSimulation from CompletedIntegratorStep makes that step the final point."""
        # Given
        model = load_model(me_model_class, "Dahlquist.fmu", TerminateInCompletedStep)

        # When
        res = model.simulate(0.0, 10.0, options = {"ncp": ncp})

        # Then
        assert res["time"][-1] == model.terminate_time
        assert res["x"][-1] == model.get("x")[0]

    def test_terminate_in_completed_step_enters_no_event_mode(self, me_model_class):
        """Test that terminateSimulation from CompletedIntegratorStep does not start an event iteration."""
        # Given
        model = load_model(me_model_class, "Dahlquist.fmu", TerminateInCompletedStep)

        # When
        model.simulate(0.0, 10.0)

        # Then
        assert model.event_mode_entered_at == []

    @pytest.mark.parametrize("ncp", [0, 500])
    def test_terminate_in_event_stores_values_after_event(self, me_model_class, ncp):
        """Test that the values after an event that asked to terminate are the final point."""
        # Given
        model = me_model_class(REFERENCE_FMU_PATHS[me_model_class] / "Stair.fmu")

        # When
        res = model.simulate(0.0, 20.0, options = {"ncp": ncp})

        # Then
        assert res["time"][-1] == STAIR_TERMINATE_TIME
        assert res["counter"][-1] == STAIR_FINAL_COUNTER

class TestCoSimulationDiscard:
    def test_discard_with_terminated_ends_result_at_last_successful_time(self):
        """Test that a discarded step with fmi2Terminated ends the result at fmi2LastSuccessfulTime."""
        # Given
        model = load_model(FMUModelCS2, "Dahlquist.fmu", DiscardStep)

        # When
        res = model.simulate(0.0, 1.0, options = {"ncp": 10})

        # Then
        assert res["time"][-1] == DISCARD_TIME

    def test_discard_without_terminated_raises(self):
        """Test that a discarded step without fmi2Terminated raises, as the step cannot be repeated."""
        # Given
        model = load_model(FMUModelCS2, "Dahlquist.fmu", DiscardStepWithoutTerminating)

        # When, Then
        with pytest.raises(FMUException, match = "discarded the communication step"):
            model.simulate(0.0, 1.0, options = {"ncp": 10})

def load_cs_model_with_log(version, log_file):
    """Loads the Dahlquist reference FMU for Co-Simulation, logging everything to log_file."""
    return load_fmu(REFERENCE_FMU_PATH / version / "Dahlquist.fmu", kind = "CS",
                    log_level = 7, log_file_name = str(log_file))

def initialize_cs_model(model):
    if hasattr(model, "setup_experiment"):
        model.setup_experiment()
    model.initialize()

def illegal_calls_logged(log_file):
    """Returns the illegal call sequences the FMU logged."""
    return [line for line in log_file.read_text().splitlines() if "Illegal call sequence" in line]

@pytest.mark.parametrize("version", ["2.0", "3.0"])
class TestTerminateAndFree:
    def test_no_terminate_after_error(self, version, tmp_path):
        """Test that an FMU that returned Error is freed without calling Terminate."""
        # Given
        log_file = tmp_path / "log.txt"
        model = load_cs_model_with_log(version, log_file)
        initialize_cs_model(model)
        model.do_step(0.0, 0.0) # the step size must be > 0, so the FMU returns Error

        # When
        del model
        gc.collect()

        # Then
        assert illegal_calls_logged(log_file) == []

    def test_terminate_is_not_repeated_when_freed(self, version, tmp_path):
        """Test that an FMU that was terminated by the user is not terminated again when freed."""
        # Given
        log_file = tmp_path / "log.txt"
        model = load_cs_model_with_log(version, log_file)
        model.simulate(0.0, 1.0)
        model.terminate()

        # When
        del model
        gc.collect()

        # Then
        assert illegal_calls_logged(log_file) == []

    def test_reset_after_error_allows_simulation(self, version, tmp_path):
        """Test that a reset after an Error makes the FMU usable and terminable again."""
        # Given
        log_file = tmp_path / "log.txt"
        model = load_cs_model_with_log(version, log_file)
        initialize_cs_model(model)
        model.do_step(0.0, 0.0) # the step size must be > 0, so the FMU returns Error
        model.reset()

        # When
        res = model.simulate(0.0, 1.0)

        # Then
        assert res["time"][-1] == 1.0

@pytest.fixture(params = [FMUModelME2, FMUModelME3, FMUModelCS3], ids = ["me2", "me3", "cs3"])
def stair_model_class(request):
    """The model classes for which the Stair reference FMU asks to terminate at t = 9."""
    return request.param

class TestTerminateWhenFmuAsks:
    def test_simulate_terminates_fmu_that_asked(self, stair_model_class):
        """Test that simulate() terminates an FMU that asked to end the simulation."""
        # Given
        model = load_model(stair_model_class, "Stair.fmu", TerminateRecorder)

        # When
        model.simulate(0.0, 20.0)

        # Then
        assert model.terminate_calls == 1

    def test_values_can_be_read_after_terminate(self, stair_model_class):
        """Test that the final values can be read from an FMU that simulate() terminated."""
        # Given
        model = load_model(stair_model_class, "Stair.fmu")

        # When
        model.simulate(0.0, 20.0)

        # Then
        assert model.get("counter")[0] == STAIR_FINAL_COUNTER

    def test_simulate_terminates_fmu_that_discarded_with_terminated(self):
        """Test that simulate() terminates an FMI 2 Co-Simulation FMU that discarded a step with fmi2Terminated."""
        # Given
        model = load_model(FMUModelCS2, "Dahlquist.fmu", DiscardStep, TerminateRecorder)

        # When
        model.simulate(0.0, 1.0, options = {"ncp": 10})

        # Then
        assert model.terminate_calls == 1

    @pytest.mark.parametrize("model_class", [FMUModelME2, FMUModelCS2, FMUModelME3, FMUModelCS3])
    def test_simulate_to_final_time_does_not_terminate(self, model_class):
        """Test that a simulation that reaches the final time leaves the FMU unterminated, for continuation runs."""
        # Given
        model = load_model(model_class, "Dahlquist.fmu", TerminateRecorder)

        # When
        model.simulate(0.0, 1.0)

        # Then
        assert model.terminate_calls == 0

    @pytest.mark.parametrize("version, kind", [("2.0", "ME"), ("3.0", "ME"), ("3.0", "CS")])
    def test_no_illegal_call_when_freed_after_terminating_run(self, version, kind, tmp_path):
        """Test that an FMU that simulate() terminated is freed without another Terminate."""
        # Given
        log_file = tmp_path / "log.txt"
        model = load_fmu(REFERENCE_FMU_PATH / version / "Stair.fmu", kind = kind,
                         log_level = 7, log_file_name = str(log_file))
        model.simulate(0.0, 20.0)

        # When
        del model
        gc.collect()

        # Then
        assert illegal_calls_logged(log_file) == []

class WarnInEveryStep:
    """Returns Warning from every completed communication step."""
    def do_step(self, current_t, step_size, new_step = True):
        status = super().do_step(current_t, step_size, new_step)
        return FMI_WARNING if status == 0 else status

class TestWarningStatus:
    @pytest.mark.parametrize("model_class", [FMUModelCS2, FMUModelCS3])
    def test_warning_from_do_step_does_not_end_simulation(self, model_class):
        """Test that a Co-Simulation step that returns Warning counts as completed."""
        # Given
        model = load_model(model_class, "Dahlquist.fmu", WarnInEveryStep)

        # When
        res = model.simulate(0.0, 1.0)

        # Then
        assert res["time"][-1] == 1.0
