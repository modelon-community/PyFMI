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

from pyfmi.fmi2 import FMUModelME2
from pyfmi.fmi3 import FMUModelME3

REFERENCE_FMU_PATH = Path(__file__).parent / 'files' / 'reference_fmus'
REFERENCE_FMU_PATHS = {
    FMUModelME2: REFERENCE_FMU_PATH / '2.0',
    FMUModelME3: REFERENCE_FMU_PATH / '3.0',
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
