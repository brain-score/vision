import brainscore_vision


def test_identifier():
    model = brainscore_vision.load_model('submission_flow_test_20270101')
    assert model.identifier == 'submission_flow_test_20270101'
