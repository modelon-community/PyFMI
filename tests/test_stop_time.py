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

from pyfmi.fmi2 import FMUModelCS2
from pyfmi.fmi3 import FMUModelCS3

REFERENCE_FMU_PATH = Path(__file__).parent / 'files' / 'reference_fmus'
REFERENCE_FMU_PATHS = {
    FMUModelCS2: REFERENCE_FMU_PATH / '2.0',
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

def load_model(model_class, fmu, *recorders):
    """Loads a reference FMU as model_class, with the given recorders mixed in."""
    recording_class = type(model_class.__name__, (*recorders, model_class), {})
    return recording_class(REFERENCE_FMU_PATHS[model_class] / fmu)

@pytest.fixture(params = [FMUModelCS2, FMUModelCS3], ids = ["cs2", "cs3"])
def cs_model_class(request):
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
