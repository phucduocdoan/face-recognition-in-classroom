from analysis.d2_ids_vs_persons import TODO, table

HEAD = "log_dir,camera,track_id,cluster,identity,status\n"


def labels(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEAD + "".join(f"{s},c,{t},k,{i},\n" for s, t, i in rows))


def test_counts(tmp_path):
    now = [("e", 1, "X01"), ("e", 2, "X02"), ("t", 3, "X01"), ("t", 4, "X03"), ("t", 5, "")]
    d = tmp_path / "labels" / "X"
    labels(d / "labels.csv", now)
    labels(d / "labels.before_ai_2026-12-29.csv", now[:2] + [("t", 3, "X04"), ("t", 4, "X03")])
    labels(tmp_path / "alt" / "X" / "labels.csv", now[:3] + [("t", 4, "X02")])
    (d / "face_pose.csv").write_text("id,n_frontal\n")
    (d / "face_pose_tracks.csv").write_text(
        "log_dir,camera,track_id,n_frontal\ne,c,1,9\ne,c,2,9\nt,c,3,9\nt,c,4,1\n")
    e, t, tot = table(tmp_path / "labels", tmp_path / "alt", {"X": ["e", "t"]})
    assert (e["ids_locked"], e["role"], e["ids_enrolled"]) == (2, "enroll", "")
    assert (t["ids_before_ai"], t["ids_locked"], t["ids_enrolled"], t["ids_not_enrolled"]) == (2, 2, 1, 1)
    assert (t["ids_profile_only"], t["ids_without_profile_only"], t["ids_alt_labels"]) == (1, 1, 2)
    assert (tot["ids_locked"], tot["ids_alt_labels"], tot["persons_estimated"]) == (3, 2, TODO)
