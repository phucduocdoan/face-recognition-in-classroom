from scripts.build_track_gallery import read_labels


def test_blank_status_counts_as_labelled(tmp_path):
    p = tmp_path / 'labels.csv'
    p.write_text('log_dir,camera,track_id,cluster,identity,status\n'
                 's1,c1,1,s000,X01,\n'
                 's1,c1,2,s000,X01,empty\n'
                 's1,c1,3,s001,,not_student\n'
                 's1,c1,4,s002,X02,unsure\n')
    assert read_labels(p).labelled.tolist() == [True, True, False, False]
