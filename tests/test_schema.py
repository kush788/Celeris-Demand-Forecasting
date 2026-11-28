from demand_forecasting.data.schema import REQUIRED_COLUMNS

def test_all_seven_assignment_files_are_declared():
    assert len(REQUIRED_COLUMNS) == 7
    assert "Units_Sold" in REQUIRED_COLUMNS["train.csv"]
    assert "Units_Sold_Forecast" in REQUIRED_COLUMNS["sample_submission.csv"]
