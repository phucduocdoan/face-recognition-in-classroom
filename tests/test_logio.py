from analysis.logio import list_logs, random_identities, write_fake_log


def test_list_logs_handles_dots_in_camera_name(tmp_path):
    ids = random_identities(2, seed=0)
    write_fake_log(tmp_path / 's1', 'CAM_05__084324.053', ids, n_tracks=2, faces_per_track=3)
    (tmp_path / 's1' / 'orphan.csv').write_text('camera\n')
    assert list(list_logs(tmp_path)) == [(tmp_path / 's1', 'CAM_05__084324.053')]
